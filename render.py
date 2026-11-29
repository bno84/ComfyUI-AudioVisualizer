"""Audio Visualizer rendering and encoding, independent of ComfyUI."""
import logging
import math
import os
import functools
import re
import time
from fractions import Fraction

import av
import numpy as np
import torch

from . import torch_render

FRAME_RATES = (30, 60)
DEFAULT_VIGNETTE = 0.0      # 0..1 maps to FFmpeg angle 0..PI/2; 0.4 preserves PI/5
DEFAULT_BAND = 0.35          # band height as a fraction of the video height
BAND_RANGE = (0.1, 0.9)
MEASURE_SHARE = 0.1          # share of the progress bar for measuring; encoding takes far longer
GAIN_RANGE = (0.25, 2.0)     # height of the loudest moment; 1.0 reaches the top of the band
MIN_BAND_H = 16
STYLES = ("(none)", "bars", "dots", "spline")
DEFAULT_FADE_IN = 0.5
DEFAULT_FADE_OUT = 1.0
DEFAULT_BAR_COUNT = 71      # fills the default 1280x720 still without downscaling
CONTAINERS = ("mp4", "webm")
CODECS = ("h265", "h264", "vp9")
AUDIO_CODECS = ("flac", "opus", "aac")
DEFAULT_CRF = {"h265": 18, "h264": 22, "vp9": 20}
COLOR = re.compile(r"(?:0x|#)?[0-9A-Fa-f]{6}(?:[0-9A-Fa-f]{2})?")
VIDEO_ENCODERS = {"h264": "libx264", "h265": "libx265", "vp9": "libvpx-vp9"}
NVENC_ENCODERS = {"h264": "h264_nvenc", "h265": "hevc_nvenc"}
AUDIO_ENCODERS = {"flac": "flac", "aac": "aac", "opus": "libopus"}
CHUNK_SAMPLES = 1024
LOG = logging.getLogger(__name__)
_NVENC_FAILURES = {}         # (encoder, width, height) -> error, so each process warns once


def _nvenc_options(quality):
    # Constant-quality VBR without a bitrate cap; cq follows the CRF scale loosely.
    return {"preset": "p4", "tune": "hq", "rc": "vbr", "cq": str(quality), "forced-idr": "1"}


def _nvenc_encoder(codec, quality, width, height, fps, device):
    """Return the NVENC encoder for this render, or None to use the software encoder.

    NVENC needs NVIDIA's driver encoder library at runtime, which containers may not expose.
    A one-frame probe at the output size finds that before rendering starts.
    """
    name = NVENC_ENCODERS.get(codec)
    # cq 0 means automatic quality in NVENC, not lossless; ROCm builds also report "cuda" devices.
    if name is None or quality == 0 or device.type != "cuda" or torch.version.cuda is None:
        return None
    key = (name, width, height)
    if key in _NVENC_FAILURES:
        return None
    try:
        context = av.CodecContext.create(name, "w")
        context.width, context.height, context.pix_fmt = width, height, "yuv420p"
        context.time_base, context.framerate = Fraction(1, fps), Fraction(fps)
        context.bit_rate = 0
        context.options = _nvenc_options(quality)
        frame = av.VideoFrame(width, height, "yuv420p")
        frame.pts, frame.time_base = 0, Fraction(1, fps)
        context.encode(frame)
        context.encode(None)
    except (ValueError, OSError, av.error.FFmpegError) as error:
        _nvenc_unavailable(key, error)
        return None
    return name


def _nvenc_unavailable(key, error):
    _NVENC_FAILURES[key] = error
    LOG.warning("Audio Visualizer: %s is unavailable for %dx%d, encoding on the CPU instead: %s",
                *key, error)


def check_encoders(codec, audio_codec):
    missing = []
    for name in (VIDEO_ENCODERS[codec], AUDIO_ENCODERS[audio_codec]):
        try:
            av.Codec(name, "w")
        except (ValueError, av.error.FFmpegError):
            missing.append(name)
    if missing:
        raise RuntimeError("Audio Visualizer's PyAV build is missing encoders: " + ", ".join(missing)
                           + ". Choose an available codec, or use a PyAV/FFmpeg build "
                           "with these encoders in ComfyUI's Python environment. "
                           "Manage PyAV with the package manager used by that environment; "
                           "installing an ffmpeg executable does not change PyAV's libraries.")


class _Audio:
    """A view over the input bytes, fed in bounded packed-float chunks."""
    def __init__(self, samples, rate, channels, start=0, duration=0):
        self.rate = rate
        self.layout = av.AudioLayout(f"{channels}c").name
        data = np.frombuffer(samples, dtype="<f4").reshape(-1, channels)
        first = round(start * rate)
        last = len(data) if duration <= 0 else min(len(data), first + round(duration * rate))
        self.data = data[first:last]

    def __len__(self):
        return len(self.data)

    def frame(self, position):
        # Packed floats avoid a transpose and PyAV's eight-channel planar-array limitation.
        chunk = np.ascontiguousarray(self.data[position:position + CHUNK_SAMPLES].reshape(1, -1),
                                     dtype=np.float32)
        frame = av.AudioFrame.from_ndarray(chunk, format="flt", layout=self.layout)
        frame.sample_rate, frame.time_base, frame.pts = self.rate, Fraction(1, self.rate), position
        return frame

def _streams(container, width, height, fps, codec, quality, audio_codec, bitrate, audio, encoder=None):
    nvenc = encoder is not None
    video = container.add_stream(encoder or VIDEO_ENCODERS[codec], rate=fps)
    video.width, video.height, video.pix_fmt = width, height, "yuv420p"
    video.codec_context.gop_size = fps * 10
    video.options = {"preset": "veryfast" if codec == "h264" else "slow",
                     "crf": str(quality), "forced-idr": "1"}
    if nvenc:
        video.bit_rate = 0
        video.options = _nvenc_options(quality)
    elif codec == "h264":
        # PyAV's default slice threading scales poorly; frame threads encode faster on 2+ cores.
        video.codec_context.thread_type = "AUTO"
    elif codec == "vp9":
        video.bit_rate = 0
        video.options = {"deadline": "good", "cpu-used": "2", "row-mt": "1", "crf": str(quality)}
        if quality == 0:
            video.options["lossless"] = "1"
    if codec == "h265":
        video.codec_context.codec_tag = "hvc1"
    if codec == "h265" and not nvenc:
        video.options["x265-params"] = "log-level=warning:open-gop=0:min-keyint=1"
    encoder = av.Codec(AUDIO_ENCODERS[audio_codec], "w")
    rates = encoder.audio_rates
    rate = 48000 if audio_codec == "opus" else audio.rate
    if rates and rate not in rates:
        rate = min(rates, key=lambda value: abs(value - rate))
    sound = container.add_stream(AUDIO_ENCODERS[audio_codec], rate=rate)
    sound.layout = audio.layout
    if audio_codec == "flac":
        sound.codec_context.format = "s32"  # FFmpeg's FLAC encoder stores 24-bit samples.
    else:
        sound.bit_rate = bitrate * 1000
    return video, sound


def _video_frame(planes, width, height):
    frame = av.VideoFrame(width, height, "yuv420p")
    for destination, data in zip(frame.planes, planes):
        padded = np.frombuffer(destination, dtype=np.uint8).reshape(destination.height, destination.line_size)
        padded[:, :destination.width] = data
    return frame


def render(pixels, width, height, samples, sample_rate, channels, output, *, style="bars", color="#9750c4",
           dot=17, gain=1.3, glow=0.0, trail=0.0, codec="h264", crf=-1, audio_codec="flac", audio_bitrate=192,
           start=0.0, duration=0.0, fps=60, aac_bitrate=192, h264_crf=22, h265_crf=18, metadata=None, on_frame=None,
           band_height=DEFAULT_BAND, vignette=DEFAULT_VIGNETTE,
           fade_in=DEFAULT_FADE_IN, fade_out=DEFAULT_FADE_OUT, container="mp4", vp9_crf=20, stereo_mirror=False, stereo_gap=0, line_thickness=2.0, bar_count=DEFAULT_BAR_COUNT, device=None,
           report=None, optimize_size=False):
    """Render MP4 or WebM using torch on the selected device. Inputs remain rgb24 and interleaved f32le bytes.

    band_height is the band's fraction of image height (0.1 to 0.9). gain 1.0
    makes the measured loudest moment reach the top of the band; (none) skips it.
    vignette controls edge darkening from 0 (disabled) to 1; 0.4 reproduces PI/5.
    crf >= 0 overrides the selected codec's CRF for legacy API prompts.
    Duration zero means the remainder of the audio. Fades affect video only,
    each lasting 0 to 3 seconds; zero disables the corresponding fade.
    Progress/cancellation callbacks run during measurement and encoding. Return the frame count.
    A report dict, when given, receives the device, encoder, fallbacks and timings; see format_report.
    optimize_size downscales the still for bars, by at most 10% of its width, so identical bars fill the band.
    """
    if container not in CONTAINERS:
        raise ValueError(f"unknown container {container!r}")
    if container == "webm" and (codec != "vp9" or audio_codec != "opus"):
        raise ValueError("WebM requires VP9 video and Opus audio; choose vp9 and opus, or MP4")
    style = "(none)" if style == "none" else style
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}")
    if codec not in CODECS:
        raise ValueError(f"unknown codec {codec!r}")
    if audio_codec not in AUDIO_CODECS:
        raise ValueError(f"unknown audio codec {audio_codec!r}")
    if fps not in FRAME_RATES:
        raise ValueError(f"unsupported frame rate {fps!r}: choose 30 or 60")
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError(f"image is {width}x{height}: yuv420p needs a positive even width and height")
    notes, downscale, still_size = [], None, (width, height)
    if (optimize_size and style == "bars" and isinstance(bar_count, int) and 8 <= bar_count <= 256
            and isinstance(stereo_gap, int) and stereo_gap >= 0 and len(pixels) == width * height * 3):
        fitted = torch_render.fitted_size(width, height, bar_count, stereo_mirror, stereo_gap)
        if fitted and not _band_fits(fitted[1], band_height):
            fitted = None                    # keep a still the band fits rather than fail validation
        if fitted:
            resizing = time.perf_counter()
            pixels = torch_render.resize_still(pixels, width, height, *fitted)
            downscale = time.perf_counter() - resizing
            notes.append(f"Still downscaled from {width}x{height} to {fitted[0]}x{fitted[1]} so the bars fill the band")
            width, height = fitted
    color = color.strip()
    band_h = 0
    if style != "(none)":
        if style == "spline" and not 1 <= line_thickness <= 32:
            raise ValueError("line_thickness must be 1 to 32 pixels")
        if not isinstance(stereo_gap, int) or stereo_gap < 0 or (stereo_mirror and (width-stereo_gap)//2 < torch_render.MIN_MIRRORED_HALF):
            raise ValueError("stereo_gap must leave at least 128 pixels per stereo half")
        if style == "bars":
            if not isinstance(bar_count, int) or isinstance(bar_count, bool) or not 8 <= bar_count <= 256:
                raise ValueError("bar_count must be an integer from 8 to 256")
            available = (width-stereo_gap)//2 if stereo_mirror else width
            if available < 2 * bar_count + 2:
                raise ValueError(f"bar_count {bar_count} needs at least {2*bar_count+2} pixels per spectrum")
            # optimize_size keeps the bar spacing, so the still's own size decides.
            warning = thin_bars_warning(*still_size, bar_count, stereo_mirror, stereo_gap, optimize_size)
            if warning:
                notes.append(warning)
                LOG.warning("Audio Visualizer: %s", warning)
        if not COLOR.fullmatch(color):
            raise ValueError(f"color {color!r}: use #RRGGBB, 0xRRGGBB or RRGGBB, optionally followed by two alpha digits")
        band_h = 2 * round(height * band_height / 2)
        if not BAND_RANGE[0] <= band_height <= BAND_RANGE[1]:
            raise ValueError(f"band_height {band_height}: use {BAND_RANGE[0]} to {BAND_RANGE[1]} of the video height")
        if band_h < max(MIN_BAND_H, dot if style == "dots" else 0):
            raise ValueError(f"band_height {band_height} is {band_h}px of this {height}px image: too low for the band")
        required_height = band_h + torch_render.BOTTOM_MARGIN
        if height < required_height:
            raise ValueError(f"image is {height}px tall: the visualizer band needs {required_height}px")
        if not GAIN_RANGE[0] <= gain <= GAIN_RANGE[1]:
            raise ValueError(f"gain {gain}: use {GAIN_RANGE[0]} to {GAIN_RANGE[1]}, 1.0 reaching the top of the band")
        if not 0 <= glow <= 1 or not 0 <= trail <= .99:
            raise ValueError("glow must be 0 to 1; trail must be 0 to 0.99")
        if style == "dots" and not 4 <= dot <= 64:
            raise ValueError("dot spacing must be 4 to 64 pixels")
    if not 0 <= vignette <= 1:
        raise ValueError(f"vignette {vignette}: use 0.0 to 1.0; 0 disables it")
    for name, value in (("fade_in", fade_in), ("fade_out", fade_out)):
        if not 0 <= value <= 3:
            raise ValueError(f"{name} {value}: use 0.0 to 3.0 seconds; 0 disables it")
    for name, value in (("start", start), ("duration", duration)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number of seconds")
    quality = crf if crf >= 0 else {"h264": h264_crf, "h265": h265_crf, "vp9": vp9_crf}[codec]
    bitrate = aac_bitrate if audio_codec == "aac" else audio_bitrate
    max_crf = 63 if codec == "vp9" else 51
    if not 0 <= quality <= max_crf:
        raise ValueError(f"CRF must be 0 to {max_crf}")
    if audio_codec != "flac" and not 32 <= bitrate <= 512:
        raise ValueError("audio bitrate must be 32 to 512 kbit/s")
    if sample_rate <= 0 or not 1 <= channels <= 8 or len(samples) % (4 * channels):
        raise ValueError("audio needs a positive sample rate and complete float32 samples in 1 to 8 channels")
    if len(pixels) != width * height * 3:
        raise ValueError("pixels must contain exactly width * height * 3 rgb24 bytes")
    if start >= len(samples) / (4 * channels * sample_rate):
        raise ValueError(f"start {start}s is past the end of the audio")
    audio = _Audio(samples, sample_rate, channels, start, duration)
    dur = len(audio) / audio.rate
    frames = int(dur * fps)
    if frames < 1:
        raise ValueError("duration is shorter than one output frame")
    fade_in, fade_out = min(fade_in, dur), min(fade_out, dur)
    check_encoders(codec, audio_codec)
    started = time.perf_counter()
    report = {} if report is None else report
    report.update(frames=frames, width=width, height=height, fps=fps, style=style, codec=codec,
                  quality=quality, audio_codec=audio_codec, container=container,
                  audio_bitrate=None if audio_codec == "flac" else (aac_bitrate if audio_codec == "aac" else audio_bitrate),
                  audio_seconds=len(audio) / audio.rate, sample_rate=audio.rate, channels=channels,
                  cpus=_cpu_count(), cpu_quota=_cpu_quota(), cpu_model=_cpu_model(),
                  versions=f"torch {torch.__version__}, PyAV {av.__version__}, FFmpeg {av.ffmpeg_version_info}",
                  fallbacks=[], notes=notes, downscale=downscale)
    measure_units = int(frames * MEASURE_SHARE / (1 - MEASURE_SHARE)) if style != "(none)" else 0
    total, shown = frames + measure_units, 0

    def measuring(written, _frames):
        nonlocal shown
        shown = max(shown, written * measure_units // frames)
        if on_frame:
            on_frame(shown, total)

    def attempt(device, encoder):
        nonlocal shown
        shown = 0
        if on_frame:
            on_frame(0, total)
        began, rendering, cpu_began = time.perf_counter(), [0.0], time.process_time()
        timings = {"composition": 0.0}
        _gpu_memory(device, reset=True)

        def analysis_progress(written, count):
            # Callback exceptions originate outside torch, even if they are RuntimeErrors.
            try:
                measuring(written, count)
            except Exception as error:
                raise _ProgressError from error

        def renderer_call(fn, *args):
            called = time.perf_counter()
            try:
                return fn(*args)
            except _ProgressError as error:
                raise error.__cause__ from None
            except (RuntimeError, MemoryError) as error:
                if device.type == "cuda" and torch_render.is_backend_error(error):
                    LOG.warning("Audio Visualizer GPU renderer failed, retrying on CPU: %s", error)
                    report["fallbacks"].append(f"GPU renderer failed, rendered again on the CPU: {error}")
                    raise _RetryOnCPU from error
                raise
            finally:
                rendering[0] += time.perf_counter() - called

        rendered = renderer_call(
            functools.partial(torch_render.render_frames, timings=timings), pixels, width, height, audio.data, audio.rate, av.AudioLayout(audio.layout),
            style, band_h, dot, fps, gain, color, glow, trail, vignette, fade_in, fade_out, stereo_mirror,
            stereo_gap, line_thickness, bar_count, device, frames, analysis_progress if on_frame else None)
        analysis = rendering[0]
        try:
            _write(output, container, metadata, width, height, fps, codec, quality, audio_codec, bitrate,
                   audio, frames, fade_in, renderer_call, rendered, on_frame, measure_units, total, encoder,
                   timings)
        except av.error.FFmpegError as error:
            if encoder is None:
                raise
            raise _RetryWithoutNVENC from error
        finally:
            rendered.close()
        elapsed = time.perf_counter() - began
        cuda = device.type == "cuda"
        report.update(device=str(device), gpu=_gpu_name(device) if cuda else None,
                      gpu_peak=_gpu_memory(device),
                      encoder=encoder or VIDEO_ENCODERS[codec], encoder_settings=_encoder_settings(codec, encoder),
                      before=began - started, analysis=analysis, waiting=rendering[0] - analysis,
                      attempt=elapsed, cpu_time=time.process_time() - cpu_began,
                      output_bytes=os.path.getsize(output),
                      total=time.perf_counter() - started + (downscale or 0), **timings)
        LOG.info("Audio Visualizer: %d frames at %dx%d rendered on %s, encoded with %s in %.1f s "
                 "(analysis %.1f s, waiting for frames %.1f s, video encoding %.1f s, CPU time %.1f s; %s)",
                 frames, width, height, device, report["encoder"], elapsed, analysis, report["waiting"],
                 report["video"], report["cpu_time"], _cpu_text(report))

    def run(device):
        # NVENC does not depend on the render device, so a CPU retry still uses it.
        encoder = _nvenc_encoder(codec, quality, width, height, fps, requested)
        failure = _NVENC_FAILURES.get((NVENC_ENCODERS.get(codec), width, height))
        if encoder is None and failure is not None:
            _note(f"{NVENC_ENCODERS[codec]} unavailable, encoded with {VIDEO_ENCODERS[codec]}: {failure}")
        try:
            attempt(device, encoder)
            return
        except _RetryWithoutNVENC as failure:
            error = failure.__cause__
        # Leave the exception scope before retrying, so the failed attempt can be released.
        _nvenc_unavailable((encoder, width, height), error)
        _note(f"{encoder} failed while encoding, encoded again with {VIDEO_ENCODERS[codec]}: {error}")
        attempt(device, None)

    def _note(text):
        if text not in report["fallbacks"]:
            report["fallbacks"].append(text)

    device = torch.device(device or "cpu")
    if device.type != "cuda":
        device = torch.device("cpu")
    requested = device
    try:
        run(device)
    except _RetryOnCPU:
        pass
    else:
        return frames
    # Leave the exception scope before retrying, so failed GPU tensors can be released.
    run(torch.device("cpu"))
    return frames


def thin_bars_warning(width, height, count, mirrored, gap, optimize):
    """A warning for bars too thin for 4:2:0 video on this still, or None."""
    part = (width - gap) // 2 if mirrored else width
    layout = torch_render.bar_layout(part, count, mirrored)
    if layout is None or layout[1] >= torch_render.CLEAN_SPACING:
        return None
    suggestion = torch_render.suggested_bar_count(width, height, mirrored, gap, optimize)
    advice = f"Use {suggestion} bars instead." if suggestion else "Use a wider image."
    return f"Warning: too many bars for this width; they'll look uneven. {advice}"


def _band_fits(height, band_height):
    """Whether a still this tall passes the band checks in render."""
    if not isinstance(band_height, (int, float)) or not BAND_RANGE[0] <= band_height <= BAND_RANGE[1]:
        return True                          # validation reports the band_height itself
    band_h = 2 * round(height * band_height / 2)
    return band_h >= MIN_BAND_H and height >= band_h + torch_render.BOTTOM_MARGIN


def format_report(report):
    """Plain-text summary of a render: what ran where, and where the time went."""
    frames, total, attempt = report["frames"], report["total"], report["attempt"]
    seconds = frames / report["fps"]
    audio = f" + {report['audio_codec']}" + (f" {report['audio_bitrate']} kbps" if report["audio_bitrate"] else "")
    size = report["output_bytes"]
    device = report["device"] + (f" ({report['gpu']})" if report.get("gpu") else "")
    if report.get("gpu_peak") is not None:
        device += f", peak GPU memory {report['gpu_peak'] / 2**20:.0f} MiB"
    cpu = report.get("cpu_model") or "CPU"
    busy = report["cpu_time"] / attempt if attempt else 0
    steps = [
        ("Still downscale for optimize_size", report.get("downscale") or 0),
        ("Checks and failed attempts before the final render", report["before"]),
        ("Spectrum analysis and level measurement", report["analysis"]),
        ("Waiting for rendered frames", report["waiting"]),
        ("Handing frames to the encoder", report["handoff"]),
        ("Video encoding and muxing", report["video"]),
        ("Audio encoding and muxing", report["audio"]),
        ("Finishing the file", report["finish"]),
    ]
    other = total - sum(value for _, value in steps)
    lines = [
        f"Output: {frames} frames ({seconds:.1f} s) at {report['width']}x{report['height']}, {report['fps']} fps, "
        f"{report['style']}; {report['codec']} CRF {report['quality']}{audio} in {report['container']}; "
        f"{size / 1e6:.1f} MB ({8 * size / seconds / 1e6:.2f} Mbit/s)",
        f"Audio: {report['audio_seconds']:.1f} s at {report['sample_rate']} Hz, {report['channels']} channels",
        f"Renderer: {device}",
        f"Encoder: {report['encoder']} ({report['encoder_settings']})",
        f"CPU: {cpu}; {_cpu_text(report)}; {report['cpu_time']:.1f} s CPU time, "
        f"{busy:.1f} cores busy on average",
        f"Software: {report['versions']}",
        "",
        f"Time: {total:.1f} s, {1000 * total / frames:.1f} ms per frame, {seconds / total:.1f}x realtime",
    ]
    if report.get("downscale") is not None:
        # Usually milliseconds; show it whenever the still was resized.
        lines.append(f"  {steps[0][0]}: {1000 * report['downscale']:.0f} ms")
    lines += [f"  {label}: {value:.1f} s" for label, value in steps[1:]
              if value >= .05 or label.startswith(("Spectrum", "Waiting", "Video"))]
    if other >= .05:
        lines.append(f"  Other (progress updates, bookkeeping): {other:.1f} s")
    note = "runs alongside encoding" if report["device"].startswith("cuda") else "included in waiting above"
    lines.append(f"  Frame rendering busy time ({note}): {report['composition']:.1f} s")
    if report.get("notes"):
        lines.append("Notes:")
        lines += [f"  - {text}" for text in report["notes"]]
    lines.append("Fallbacks: none" if not report["fallbacks"] else "Fallbacks:")
    lines += [f"  - {text}" for text in report["fallbacks"]]
    return "\n".join(lines)


def _gpu_memory(device, reset=False):
    """Peak GPU memory in bytes, best effort: the report must never break a render."""
    if device.type != "cuda":
        return None
    try:
        if reset:
            torch.cuda.reset_peak_memory_stats(device)
            return None
        return torch.cuda.max_memory_allocated(device)
    except Exception:
        return None


def _gpu_name(device):
    try:
        return torch.cuda.get_device_name(device)
    except Exception:
        return None


def _encoder_settings(codec, encoder):
    if encoder is not None:
        return "NVENC preset p4, constant quality"
    return {"h264": "veryfast preset, frame threads", "h265": "slow preset",
            "vp9": "good deadline, cpu-used 2, row multithreading"}[codec]


@functools.cache
def _cpu_model():
    # Linux only: no subprocesses (the platform module starts one on macOS) and no
    # environment lookups (the registry's scanner flags those).
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as info:
            for line in info:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _cpu_text(report):
    quota = report.get("cpu_quota")
    return f"{report['cpus']} CPUs available" + (f", quota {quota:.2g} CPUs" if quota else ", no CPU quota")


def _cpu_quota():
    """The container's CPU limit in cores (cgroup v2 or v1), or None when unlimited or unknown."""
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="ascii") as limit:
            quota, period = limit.read().split()[:2]
    except (OSError, ValueError):
        try:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="ascii") as q, \
                    open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="ascii") as p:
                quota, period = q.read().strip(), p.read().strip()
        except (OSError, ValueError):
            return None
    try:
        quota, period = int(quota), int(period)
    except ValueError:                      # "max": no limit
        return None
    return quota / period if quota > 0 and period > 0 else None


def _cpu_count():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 0


class _ProgressError(Exception):
    pass


class _RetryOnCPU(Exception):
    pass


class _RetryWithoutNVENC(Exception):
    pass


def _write(output, format_name, metadata, width, height, fps, codec, quality, audio_codec, bitrate,
           audio, frames, fade_in, renderer_call, rendered, on_frame, measure_units, total, encoder=None,
           timings=None):
    # Reserve a random sibling with normal output permissions, respecting the umask.
    # mkstemp's owner-only mode would survive os.replace and break shared outputs.
    # Close the fd before PyAV opens it, including on Windows.
    output = os.fspath(output)
    temporary = os.path.join(os.path.dirname(os.path.abspath(output)),
                             f".audio-viz-{os.urandom(16).hex()}.{format_name}")
    os.close(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
    timings = {} if timings is None else timings
    for key in ("handoff", "video", "audio", "finish"):
        timings.setdefault(key, 0.0)

    def timed(key, since):
        timings[key] += time.perf_counter() - since
    try:
        options = ({"movflags": "+faststart+use_metadata_tags"} if format_name == "mp4"
                   else {"cues_to_front": "1"})
        with av.open(temporary, "w", format=format_name, options=options) as container:
            container.metadata.update(metadata or {})
            video, sound = _streams(container, width, height, fps, codec, quality, audio_codec, bitrate, audio,
                                    encoder)

            def encode_audio(frame):
                # AudioStream resamples to the encoder's sample format/rate.
                since = time.perf_counter()
                for packet in sound.encode(frame):
                    container.mux(packet)
                timed("audio", since)

            positions = iter(range(0, len(audio), CHUNK_SAMPLES))
            position = next(positions, None)
            for n in range(frames):
                while position is not None and position / audio.rate < n / fps + .1:
                    encode_audio(audio.frame(position))
                    position = next(positions, None)
                planes = renderer_call(next, rendered)
                since = time.perf_counter()
                frame = _video_frame(planes, width, height)
                frame.pts, frame.time_base = n, Fraction(1, fps)
                if n == math.ceil(fade_in * fps) + 1:
                    frame.pict_type = av.video.frame.PictureType.I
                timed("handoff", since)
                since = time.perf_counter()
                for packet in video.encode(frame):
                    container.mux(packet)
                timed("video", since)
                if on_frame:
                    on_frame(measure_units + n + 1, total)
            if position is not None:
                encode_audio(audio.frame(position))
            for position in positions:
                encode_audio(audio.frame(position))
            since = time.perf_counter()
            for packet in video.encode():
                container.mux(packet)
            timed("video", since)
            encode_audio(None)
            since = time.perf_counter()
        # Closing writes the index; MP4 FastStart then moves it to the front.
        os.replace(temporary, output)
        timed("finish", since)
        if on_frame:
            on_frame(total, total)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
