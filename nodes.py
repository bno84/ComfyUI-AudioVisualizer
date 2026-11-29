import os
from pathlib import Path

import folder_paths

from . import render as R
from .metadata import video_metadata

try:
    from comfy_execution.graph_utils import ExecutionBlocker
except ImportError:  # older ComfyUI
    from comfy_execution.graph import ExecutionBlocker

CATEGORY = "audio/visualize"


DEFAULT_STILL = Path(__file__).parent / "web" / "default-still.png"


def _version():
    import re
    try:
        text = (Path(__file__).parent / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return "(unknown version)"
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    return match.group(1) if match else "(unknown version)"


VERSION = _version()


def default_still():
    """The still used without a connected image, as a [1, H, W, 3] float image batch."""
    import numpy as np
    import torch
    from PIL import Image
    with Image.open(DEFAULT_STILL) as picture:
        pixels = np.asarray(picture.convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(pixels)[None]


class AudioVisualizer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"lazy": True}),
                "enabled": ("BOOLEAN", {"default": True, "tooltip": "off = render nothing and block the video "
                                                                    "output; image and audio aren't requested"}),
                "filename_prefix": ("STRING", {"default": "video/song_visualizer"}),
                "style": (list(R.STYLES), {"tooltip": "bars: adjustable bar count. dots: LED matrix. spline: smooth spectrum line. (none): still image and audio only"}),
                "bar_count": ("INT", {"default": R.DEFAULT_BAR_COUNT, "min": 8, "max": 256, "tooltip": "Number of bars per spectrum (per side with stereo mirroring). Needs at least two output pixels per bar plus margins; bars under four pixels apart look uneven in video."}),
                "line_thickness": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 32.0, "step": 0.5, "tooltip": "Spline stroke thickness in output-image pixels."}),
                "stereo_mirror": ("BOOLEAN", {"default": False, "tooltip": "Left/right channels mirrored horizontally; bass outside, treble toward the center. Mono repeats."}),
                "stereo_gap": ("INT", {"default": 0, "min": 0, "max": 8192, "tooltip": "Center gap in pixels; each half needs at least 128 pixels."}),
                "dot_spacing": ("INT", {"default": 17, "min": 4, "max": 64, "display": "slider",
                                        "tooltip": "Distance between LED dots in pixels; also scales their diameter"}),
                "color": ("COLOR", {"default": "#9750c4", "tooltip": "Spectrum color in #RRGGBB, 0xRRGGBB or RRGGBB format, with optional trailing alpha digits."}),
                "band_height": ("FLOAT", {"default": R.DEFAULT_BAND, "min": R.BAND_RANGE[0], "max": R.BAND_RANGE[1],
                                          "step": 0.01, "display": "slider",
                                          "tooltip": "height of the spectrum band as a fraction of the video height"}),
                "gain": ("FLOAT", {"default": 1.3, "min": R.GAIN_RANGE[0], "max": R.GAIN_RANGE[1], "step": 0.05,
                                   "display": "slider",
                                   "tooltip": "height of the loudest moment, measured from the audio: 1.0 just "
                                              "reaches the top of the band, 1.3 clips the loudest peaks"}),
                "glow": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "display": "slider",
                                   "tooltip": "opacity of the blurred halo around bars; 0 disables it"}),
                "trail": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.99, "step": 0.01, "display": "slider",
                                    "tooltip": "per-frame brightness kept as bars fall; 0 disables it"}),
                "vignette": ("FLOAT", {"default": R.DEFAULT_VIGNETTE, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "display": "slider",
                                       "tooltip": "edge darkening: 0 disables it, 0.4 matches the original, 1 is strongest"}),
                "fade_in": ("FLOAT", {"default": R.DEFAULT_FADE_IN, "min": 0.0, "max": 3.0,
                                      "step": 0.1, "display": "slider",
                                      "tooltip": "Visual fade from black in seconds; 0 disables it. Audio is unchanged."}),
                "fade_out": ("FLOAT", {"default": R.DEFAULT_FADE_OUT, "min": 0.0, "max": 3.0,
                                       "step": 0.1, "display": "slider",
                                       "tooltip": "Visual fade to black in seconds; 0 disables it. Audio is unchanged."}),
                "fps": (list(R.FRAME_RATES), {"default": 60}),
                "start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.1,
                                    "tooltip": "seconds into the audio"}),
                "duration": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.1,
                                       "tooltip": "seconds; 0 = to the end"}),
                "container": (list(R.CONTAINERS), {"default": "mp4",
                               "tooltip": "WebM requires VP9 + Opus. MP4 uses FastStart."}),
                "video_codec": (list(R.CODECS), {"default": "h264"}),
                "h265_crf": ("INT", {"default": R.DEFAULT_CRF["h265"], "min": 0, "max": 51}),
                "h264_crf": ("INT", {"default": R.DEFAULT_CRF["h264"], "min": 0, "max": 51}),
                "vp9_crf": ("INT", {"default": R.DEFAULT_CRF["vp9"], "min": 0, "max": 63}),
                "audio_codec": (list(R.AUDIO_CODECS), {"default": "flac",
                                  "tooltip": "FLAC: lossless 24-bit. AAC / Opus: adjustable bitrate."}),
                "aac_bitrate": ("INT", {"default": 192, "min": 32, "max": 512,
                                      "tooltip": "AAC bitrate in kbit/s"}),
                "opus_bitrate": ("INT", {"default": 192, "min": 32, "max": 512,
                                        "tooltip": "Opus bitrate in kbit/s"}),
                "crf": ("INT", {"default": -1, "min": -1, "max": 51,
                                "tooltip": "Legacy workflow CRF; migrated to the selected codec control"}),
            },
            # Optional so API prompts saved before it still validate; the
            # frontend shows it beside bar_count.
            "optional": {
                "optimize_size": ("BOOLEAN", {"default": True, "tooltip": "Downscales the still if needed, so identical bars fill the band. Otherwise the leftover width becomes extra outer margin. Removes at most 10% of the width."}),
                "image": ("IMAGE", {"lazy": True, "tooltip": "the still; sets the video size, odd sides +1px "
                                                             "(first image of a batch). Unconnected or bypassed: "
                                                             "the pack's default still, 1280x720"}),
                # Player info, link-only: unconnected or empty means nothing is written.
                "title": ("STRING", {"forceInput": True, "tooltip": "Video title; players such as Dragon Player show it."}),
                "artist": ("STRING", {"forceInput": True, "tooltip": "Video artist."}),
                "comment": ("STRING", {"forceInput": True, "tooltip": "Video comment, such as the music style."}),
                "lyrics": ("STRING", {"forceInput": True, "tooltip": "Video lyrics."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "report")
    OUTPUT_TOOLTIPS = ("The rendered video file.",
                       "Render cost breakdown: device, encoder, fallbacks and the time spent on "
                       "analysis, rendering and encoding.")
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = ("🎵 Still image + audio → 30 or 60 fps MP4 or WebM with a constant-Q spectrum band along the bottom, "
                   "rendered with torch on CUDA/ROCm or CPU and encoded by PyAV. Saves to the output folder with the workflow embedded.")

    def check_lazy_status(self, enabled, **inputs):
        # An unconnected optional image is absent, not None; asking for it would be an error.
        return [name for name in ("image", "audio") if enabled and name in inputs and inputs[name] is None]

    def run(self, audio, enabled, filename_prefix, style, gain, color, glow, trail, crf, audio_codec,
            start, duration, prompt=None, extra_pnginfo=None, fps=60, aac_bitrate=192, h264_crf=22, h265_crf=18,
            video_codec="h264", opus_bitrate=192, dot_spacing=17, codec=None, audio_bitrate=None, dot=None,
            band_height=R.DEFAULT_BAND, vignette=R.DEFAULT_VIGNETTE,
            fade_in=R.DEFAULT_FADE_IN, fade_out=R.DEFAULT_FADE_OUT, title="", artist="", comment="", lyrics="",
            container="mp4", vp9_crf=20, stereo_mirror=False, stereo_gap=0, line_thickness=2.0, bar_count=R.DEFAULT_BAR_COUNT,
            image=None, optimize_size=True):
        if not enabled:
            return {"ui": {}, "result": (ExecutionBlocker(None), "Audio Visualizer disabled: nothing rendered.")}
        import comfy.model_management as mm
        import comfy.utils
        from comfy.cli_args import args
        from comfy_api.latest import InputImpl

        import torch.nn.functional as F
        still = (default_still() if image is None else image)[0, :, :, :3]
        height, width = still.shape[:2]
        if width % 2 or height % 2:                          # yuv420p needs even sizes: repeat the last row/column
            still = F.pad(still.permute(2, 0, 1)[None], (0, width % 2, 0, height % 2), mode="replicate")[0]
            still = still.permute(1, 2, 0)
            height, width = still.shape[:2]
        pixels = (still * 255).round().clamp(0, 255).byte().cpu().numpy().tobytes()
        waveform = audio["waveform"][0]                      # [channels, samples]
        samples = waveform.t().contiguous().float().cpu().numpy().astype("<f4").tobytes()

        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            f"{filename_prefix}_{style}", folder_paths.get_output_directory(), width, height)
        file = f"{name}_{counter:05}_.{container}"
        metadata = None if args.disable_metadata else video_metadata(
            extra_pnginfo, prompt, title=title, artist=artist, comment=comment, lyrics=lyrics)

        bar = None

        def on_frame(written, total):
            nonlocal bar
            mm.throw_exception_if_processing_interrupted()
            bar = bar or comfy.utils.ProgressBar(total)
            bar.update_absolute(written, total)

        path = os.path.join(folder, file)
        device = mm.get_torch_device()
        report = {}
        R.render(pixels, width, height, samples, audio["sample_rate"], waveform.shape[0], path,
                 style=style, color=color, dot=dot_spacing if dot is None else dot, gain=gain, glow=glow, trail=trail, codec=codec or video_codec, crf=crf,
                 audio_codec=audio_codec, audio_bitrate=opus_bitrate if audio_bitrate is None else audio_bitrate,
                 start=start, duration=duration,
                 fps=fps, aac_bitrate=aac_bitrate, h264_crf=h264_crf, h265_crf=h265_crf, metadata=metadata, on_frame=on_frame,
                 band_height=band_height, vignette=vignette, fade_in=fade_in, fade_out=fade_out,
                 container=container, vp9_crf=vp9_crf, stereo_mirror=stereo_mirror, stereo_gap=stereo_gap, line_thickness=line_thickness, bar_count=bar_count, optimize_size=optimize_size,
                 device=device if device.type == "cuda" else "cpu", report=report)
        text = f"Audio Visualizer {VERSION}\n{R.format_report(report)}"
        return {"ui": {"images": [{"filename": file, "subfolder": subfolder, "type": "output"}], "animated": (True,)},
                "result": (InputImpl.VideoFromFile(path), text)}


NODE_CLASS_MAPPINGS = {"AudioVisualizer": AudioVisualizer}
NODE_DISPLAY_NAME_MAPPINGS = {"AudioVisualizer": "🎵 Audio visualizer video (still + spectrum)"}
