"""Compare torch frames to frozen x86 FFmpeg reference data."""
import hashlib
import importlib
import json
import math
from pathlib import Path
import platform
import tempfile
import unittest
from unittest.mock import patch

import av
import numpy as np
import torch

from test_nodes import package

R = importlib.import_module(package.__name__ + ".render")
T = R.torch_render

WIDTH, HEIGHT, BAND, GAP = 640, 360, 126, 13
TESTS = Path(__file__).parent


def ffmpeg_bar_heights(masks, width, count, stereo, gap):
    """Per-bar heights read from FFmpeg masks drawn with the former geq grid.

    That grid lit mod(X, W/columns) < W/columns - margin after a leading
    margin; bar k starts at the first pixel past k * W/columns.
    """
    part = (width - gap) // 2 if stereo else width
    x, inner, _, _, _ = T._band_geometry("bars", part, 17, count)
    starts = [math.ceil(k * inner / count) for k in range(count)]
    lit = masks.sum(axis=1)                         # lit rows per pixel column
    if not stereo:
        return [lit[:, starts]]
    left = [x + start for start in starts]
    return [lit[:, left], lit[:, [width - 1 - column for column in left]]]


def bar_masks(heights, width, band, count, stereo, gap):
    """The current bar layout drawn with the given per-bar heights."""
    part = (width - gap) // 2 if stereo else width
    raster = T.Band("bars", part, band, 0, part, count, 17, 2, 0, torch.device("cpu"), mirrored=stereo)
    parts = [raster.mask(torch.as_tensor(h.astype(np.int64))).numpy() > 127 for h in heights]
    if not stereo:
        return parts[0]
    middle = np.zeros((len(parts[0]), band, width - 2 * part), dtype=bool)
    return np.concatenate((parts[0], middle, parts[1][..., ::-1]), axis=-1)


def audio():
    t = np.arange(round(48000 * .56)) / 48000
    samples = [(.13 + .12*np.sin(14*t+c))*np.sin(2*np.pi*((110+c*440)*t+50*t*t))
               for c in range(2)]
    return np.stack(samples, axis=1).astype("<f4")


class TorchRenderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(min(4, threads))
        cls.addClassCleanup(torch.set_num_threads, threads)
        cls.device = torch.device("cpu")
        cls.reference = np.load(TESTS / "render-reference.npz", allow_pickle=False)
        cls.addClassCleanup(cls.reference.close)
        # Bar frames changed with the identical-bar layout; see bars-reference.json.
        cls.bar_frames = np.load(TESTS / "bars-reference.npz", allow_pickle=False)
        cls.addClassCleanup(cls.bar_frames.close)

    def test_frozen_ffmpeg_frames(self):
        meta = json.loads((TESTS / "render-reference.json").read_text())
        self.check_cases(meta["cases"], audio(), self.reference)

    def test_frozen_ffmpeg_frames_with_real_audio(self):
        meta = json.loads((TESTS / "render-reference.json").read_text())
        info = meta["real_audio"]
        clip = TESTS / info["file"]
        self.assertEqual(hashlib.sha256(clip.read_bytes()).hexdigest(), info["sha256"])
        with av.open(clip) as source:
            stream = source.streams.audio[0]
            self.assertEqual(stream.sample_rate, 48000)
            self.assertEqual(stream.layout.name, "stereo")
            chunks = []
            for frame in source.decode(stream):
                pcm = frame.to_ndarray()
                self.assertEqual(pcm.dtype, np.int16)
                chunks.append(pcm.T if frame.format.is_planar else pcm.reshape(-1, 2))
        data = np.concatenate(chunks).astype(np.float32) / 32768
        self.assertEqual(len(data) / 48000, info["duration"])
        with np.load(TESTS / "fixtures" / "glitch-electronic-reference.npz", allow_pickle=False) as reference:
            self.check_cases(meta["real_cases"], data, reference)

    def check_cases(self, cases, data, reference):
        layout = av.AudioLayout("stereo")
        for case in cases:
            name, style, fps, stereo = (case[key] for key in ("name", "style", "fps", "stereo"))
            count = len(data) * fps // 48000
            band = BAND if style != "(none)" else 0
            with self.subTest(case=name):
                mask_key = name + "_mask"
                expected_masks = reference[mask_key] if mask_key in reference else None
                frames = reference
                if style == "bars":
                    # FFmpeg drew these masks on the former grid. Keep their
                    # heights and compare in the identical-bar layout instead.
                    frames = self.bar_frames
                    old_width = WIDTH if stereo else T._band_geometry("bars", WIDTH, 17, case["bars"])[1]
                    old = np.unpackbits(expected_masks, axis=-1, count=old_width).astype(bool)
                    gap = case.get("gap", GAP)
                    heights = ffmpeg_bar_heights(old, WIDTH, case["bars"], stereo, gap)
                    expected_masks = np.packbits(bar_masks(heights, WIDTH, BAND, case["bars"], stereo, gap), axis=-1)
                match, mask_frames = None, 0

                def compare_masks(first, batch):
                    nonlocal match, mask_frames
                    actual = batch.cpu().numpy() > 127
                    packed = expected_masks[first:first + len(batch)]
                    expected = np.unpackbits(packed, axis=-1, count=actual.shape[-1])
                    ratio = float((actual == expected).mean(axis=(1, 2)).min())
                    match = ratio if match is None else min(match, ratio)
                    mask_frames += len(batch)

                rendered = T.render_frames(
                    self.reference["pixels"].tobytes(), WIDTH, HEIGHT, data, 48000, layout,
                    style, band, case["dot"], fps, case.get("gain", 1.3), "#9750c4",
                    case["glow"], case["trail"], case["vignette"], case["fade_in"], case["fade_out"],
                    stereo, case.get("gap", GAP), case["thickness"], case["bars"], self.device, count, None,
                    on_mask=compare_masks if expected_masks is not None else None)
                mae, psnr = 0, math.inf
                for index, planes in enumerate(rendered):
                    if index in case["indices"]:
                        for channel, plane in enumerate(planes):
                            diff = plane.astype(np.float64) - frames[f"{name}_{index}_{channel}"]
                            mae = max(mae, float(np.abs(diff).mean()))
                            mse = float(np.square(diff).mean())
                            if mse:
                                psnr = min(psnr, 10 * math.log10(255**2 / mse))
                self.assertEqual(index + 1, count)
                height_error = None
                if expected_masks is not None:
                    self.assertEqual(mask_frames, count)
                if name + "_heights" in reference:
                    expected = reference[name + "_heights"]
                    _, inner, columns, q, _ = T._band_geometry(style, WIDTH, case["dot"], case["bars"])
                    spectrum = T.Spectrum(inner, columns, q, 48000, fps, self.device)
                    power, = spectrum.analyse(data, len(expected), stereo, layout, None)
                    rows = BAND // case["dot"] if style == "dots" else BAND
                    actual = spectrum.heights(power, case["level"], BAND, rows).cpu().numpy()
                    height_error = int(np.abs(actual - expected).max())
                print(f"\n{platform.system()}/{platform.machine()} {name}: "
                      f"mask={match} height={height_error} MAE={mae:.5f} PSNR={psnr:.3f}", flush=True)
                self.assertLessEqual(mae, .5)
                self.assertGreaterEqual(psnr, 45)
                if match is not None:
                    self.assertGreaterEqual(match, .995)
                if height_error is not None:
                    self.assertLessEqual(height_error, 1)

    def test_reduced_matmul_precision_preserves_heights(self):
        device = self.device
        layout = av.AudioLayout("5.1")
        data = np.tile(audio(), (1, 3))
        spectrum = T.Spectrum(640, 160, 55, 48000, 60, device)

        def heights():
            power, = spectrum.analyse(data, 24, False, layout, None)
            return spectrum.heights(power, 4, 126, 31)

        previous = torch.get_float32_matmul_precision()
        self.addCleanup(torch.set_float32_matmul_precision, previous)
        torch.set_float32_matmul_precision("highest")
        expected = heights()
        torch.set_float32_matmul_precision("medium")
        self.assertEqual(torch.get_float32_matmul_precision(), "medium")
        torch.testing.assert_close(heights(), expected, rtol=0, atol=0)

    def test_oversized_spectrum_uses_no_cache_and_recomputes(self):
        spectrum = T.Spectrum(3840, 64, 12, 48000, 60, self.device)
        with patch.object(spectrum, "power_batches", side_effect=AssertionError("cache pass")):
            self.assertIsNone(spectrum.analyse(None, 3600 * 60, False, None, None))

        data = audio()
        args = (self.reference["pixels"].tobytes(), WIDTH, HEIGHT, data, 48000,
                av.AudioLayout("stereo"), "bars", BAND, 17, 60, 1.3, "#9750c4",
                0, 0, 0, 0, 0, True, GAP, 2, 64, self.device, 33, None)
        cached = list(T.render_frames(*args))
        with patch.object(T, "SPECTRUM_CACHE_BYTES", 0):
            uncached = list(T.render_frames(*args))
        for a, b in zip(cached, uncached, strict=True):
            for p, q in zip(a, b, strict=True):
                np.testing.assert_array_equal(p, q)

    def test_cpu_allocator_error_reduces_the_batch(self):
        attempts = []

        def allocate(first, last):
            attempts.append((first, last))
            if last - first > 2:
                raise RuntimeError("DefaultCPUAllocator: can't allocate memory")
            return last - first

        result = list(T._batches(5, 4, self.device, allocate))
        self.assertEqual(attempts, [(0, 4), (0, 2), (2, 4), (4, 5)])
        self.assertEqual(result, [(0, 2, 2), (2, 4, 2), (4, 5, 1)])

    def test_cpu_retry_on_renderer_setup_and_mid_iteration(self):
        data = audio()
        original = T.render_frames
        for stage in ("setup", "iteration"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "render.mp4"
                args = (self.reference["pixels"].tobytes(), WIDTH, HEIGHT, data.tobytes(), 48000, 2, path)
                devices = []

                def renderer(*args, **kwargs):
                    device = args[-3].type
                    devices.append(device)
                    cpu = original(*args[:-3], self.device, *args[-2:], **kwargs)
                    if device == "cpu":
                        return cpu
                    if stage == "setup":
                        cpu.close()
                        raise RuntimeError("HIP error: unsupported operation")

                    def fail():
                        with self.assertRaises(FileNotFoundError):
                            path.stat()
                        try:
                            yield next(cpu)
                            self.assertEqual(len(list(Path(folder).glob(".audio-viz-*"))), 1)
                            raise RuntimeError("CUDA error: unsupported operation")
                        finally:
                            cpu.close()

                    return fail()

                with patch.object(T, "render_frames", side_effect=renderer), self.assertLogs(R.LOG, "WARNING"):
                    count = R.render(*args, style="(none)", fps=30, device="cuda")
                self.assertEqual(devices, ["cuda", "cpu"])
                self.assertEqual(list(Path(folder).iterdir()), [path])
                with av.open(str(path)) as result:
                    self.assertEqual(len(list(result.decode(video=0))), count)

    def test_backend_like_error_from_progress_is_not_retried(self):
        data = audio()
        original = T.render_frames
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "video.mp4"

            def renderer(*args, **kwargs):
                return original(*args[:-3], self.device, *args[-2:], **kwargs)

            def cancel(current, total):
                if current:
                    raise RuntimeError("CUDA error: cancellation callback")

            with patch.object(T, "render_frames", side_effect=renderer) as render:
                with self.assertRaisesRegex(RuntimeError, "cancellation callback"):
                    R.render(self.reference["pixels"].tobytes(), WIDTH, HEIGHT, data.tobytes(),
                             48000, 2, path, device="cuda", on_frame=cancel)
                self.assertEqual(render.call_count, 1)
                self.assertEqual(list(Path(folder).iterdir()), [])
