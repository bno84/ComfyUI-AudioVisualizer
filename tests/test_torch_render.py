"""Parity tests for the torch renderer using an ordinary CPU torch device."""
import importlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import av
import numpy as np

from test_nodes import package

try:
    import torch
except ImportError:
    torch = None

R = importlib.import_module(package.__name__ + ".render")
if torch is not None:
    T = importlib.import_module(package.__name__ + ".torch_render")


def planes(frame):
    return tuple(np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)[:, :plane.width]
                 for plane in frame.planes)


class MaskOutput:
    def __init__(self):
        self.frames = {}

    def push(self, frame):
        if frame is not None:
            self.frames[frame.pts] = frame.to_ndarray()


def reference_masks(audio, width, height, style, dot, fps, level, stereo, gap, thickness, bars, frames):
    target = MaskOutput()
    mask_source = R._MaskSource(target, audio, style, width, height, dot, fps, level, stereo, gap, thickness, bars)
    for position in range(0, len(audio), R.CHUNK_SAMPLES):
        mask_source.push(audio.frame(position))
    mask_source.push(None)
    previous = np.zeros((height, width), dtype=np.uint8)
    result = []
    for n in range(frames):
        previous = target.frames.get(n, previous)
        result.append(previous)
    return np.stack(result)


@unittest.skipIf(torch is None, "torch is not installed")
class TorchRenderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(4, cls.threads))
        cls.device = torch.device("cpu")
        cls.width, cls.height = 640, 360
        with av.open(str(Path(package.__path__[0]) / "web" / "default-still.png")) as still:
            image = next(still.decode(video=0)).reformat(cls.width, cls.height, format="rgb24")
            cls.pixels = image.to_ndarray().tobytes()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def fixture(self, name):
        return json.loads(Path(__file__).with_name(f"{name}-reference.json").read_text())["cases"]

    def test_reference_fixtures(self):
        for case in self.fixture("dots"):
            width, height, dot = case["width"], case["height"], case["dot"]
            x, inner, columns, _, margin = R._band_geometry("dots", width, dot, 64)
            band = T.Band("dots", width, height, x, inner, columns, dot, 2, margin, self.device)
            for x, y, expected in case["samples"]:
                self.assertAlmostEqual(int(band.grid[y, x]), expected, delta=1)
        for case in self.fixture("spline"):
            width, height = case["width"], case["height"]
            heights = np.array(case["heights"])
            mask = (np.arange(height)[:, None] >= height - heights).astype(np.uint8) * 255
            expected = R._spline_mask(mask, width, height, case["thickness"])
            actual = T._spline(torch.tensor(heights[None]), width, height, case["thickness"])[0]
            np.testing.assert_array_equal(actual.numpy(), expected)
        for case in self.fixture("vignette"):
            image = torch.full((case["height"], case["width"], 3), 200, dtype=torch.uint8)
            actual = T._vignette(image, case["strength"])
            for point in case["points"]:
                self.assertAlmostEqual(float(actual[point["y"], point["x"]].float().mean()), point["value"], delta=1)

    def spectrum(self, audio, style, width, height, dot, fps, level, bar_count, limit):
        graph = av.filter.Graph()
        source = audio.source(graph)
        _, _, bands, _, _ = R._spectrum(style, width, height, dot, fps, level, bar_count=bar_count)
        end = R._chain(graph, source, *bands)
        sink = graph.add("buffersink")
        end.link_to(sink)
        graph.configure()
        feed = R._Feed(audio, source)
        for _ in range(limit):
            yield (feed.read(sink).to_ndarray() > 127).sum(0)

    @staticmethod
    def audio(rate=48000, duration=.56, channels=2):
        t = np.arange(round(rate * duration)) / rate
        samples = [(.13 + .12*np.sin(14*t+c))*np.sin(2*np.pi*((110+c*440)*t+50*t*t))
                   for c in range(channels)]
        return R._Audio(np.stack(samples, axis=1).astype("<f4").tobytes(), rate, channels)

    def test_normalization_and_thresholded_heights(self):
        for style, bars, dot, fps, channels in (
            ("bars", 8, 17, 30, 1), ("bars", 64, 17, 60, 2), ("bars", 256, 17, 60, 2),
            ("dots", 64, 4, 30, 8), ("dots", 64, 17, 60, 2), ("dots", 64, 64, 30, 1),
            ("spline", 64, 17, 60, 2),
        ):
            with self.subTest(style=style, bars=bars, dot=dot, fps=fps, channels=channels):
                audio = self.audio(rate=44100, channels=channels)
                height, width = 126, self.width
                _, inner, columns, q, _ = R._band_geometry(style, width, dot, bars)
                spectrum = T.Spectrum(inner, columns, q, audio.rate, fps, self.device)
                count = 12
                power, = spectrum.analyse(audio.data, count, False, av.AudioLayout(audio.layout), None)
                expected = R.full_scale(audio, style, width, dot, fps, count, bar_count=bars)
                self.assertAlmostEqual(spectrum.full_scale(power, R.MEASURE_H), expected)
                for gain in (.25, 1.3, 2):
                    level = expected * gain**1.5
                    rows = height // dot if style == "dots" else height
                    actual = spectrum.heights(power, level, height, rows).numpy()
                    expected_heights = np.stack(list(self.spectrum(audio, style, width, height, dot, fps, level, bars, count)))
                    self.assertLessEqual(np.abs(actual - expected_heights).max(), 1)

    def compare(self, audio, style, *, glow=0, trail=0, vignette=0, fade_in=0, fade_out=0,
                stereo=False, fps=60, gain=1.3, dot=17, bars=64, thickness=4, compare_masks=True):
        width, height = self.width, self.height
        gap, band = 13, 126 if style != "(none)" else 0
        count = int(len(audio) / audio.rate * fps)
        fade_in, fade_out = min(fade_in, len(audio)/audio.rate), min(fade_out, len(audio)/audio.rate)
        level = 1
        if band:
            part_width = (width - gap) // 2 if stereo else width
            channels = R._channel_audio(audio) if stereo else [audio]
            level = min(R.full_scale(part, style, part_width, dot, fps, count, bar_count=bars)
                        for part in channels) * gain**1.5
        color = "#9750c4"
        graph, sink, source = R._composition(self.pixels, width, height, audio, style, band, dot, fps, level,
                                            color, glow, trail, vignette, fade_in, fade_out, stereo, gap,
                                            thickness, bars)
        feed = R._Feed(audio, source)
        masks = []
        actual = R._torch_frames(self.pixels, width, height, audio, style, band, dot, fps, gain, color,
                                 glow, trail, vignette, fade_in, fade_out, stereo, gap, thickness, bars,
                                 self.device, count, None, on_mask=lambda _, mask: masks.extend(mask.cpu().numpy()))
        mae, psnr = [], []
        for index, frame in enumerate(actual):
            diff = [a.astype(np.float32) - b for a, b in zip(frame, planes(feed.read(sink)))]
            mae.append([float(np.abs(d).mean()) for d in diff])
            psnr.append([10*math.log10(255**2/float(np.mean(d*d))) if np.any(d) else math.inf for d in diff])
        self.assertEqual(index + 1, count)
        self.assertLessEqual(np.max(mae), .5)
        self.assertGreaterEqual(np.min(psnr), 45)
        match = None
        if masks and compare_masks:
            x, inner, *_ = R._band_geometry(style, width, dot, bars)
            reference = reference_masks(audio, width, band, style, dot, fps, level, stereo, gap, thickness, bars, count)
            if not stereo:
                reference = reference[..., x:x+inner]
            match = ((np.stack(masks) > 127) == (reference > 127)).mean(axis=(1, 2)).min()
            self.assertGreaterEqual(match, .995)
        return match, np.max(mae, axis=0), np.min(psnr, axis=0)

    def test_raw_frames_across_styles_and_effects(self):
        audio = self.audio()
        for style in R.STYLES:
            cases = ({}, {"vignette": .7}, {"fade_in": .21, "fade_out": .42})
            if style != "(none)":
                cases += ({"glow": .7}, {"trail": .89}, {"stereo": True, "fps": 30},
                          {"glow": .7, "trail": .89, "vignette": .7, "fade_in": .21, "fade_out": .42,
                           "stereo": True, "fps": 30})
            for effects in cases:
                with self.subTest(style=style, effects=effects):
                    self.compare(audio, style, **effects)

    def test_short_clips_silence_and_mono_duplication(self):
        short = self.audio(duration=.06)
        self.compare(short, "bars", fade_in=2, fade_out=3, compare_masks=False)
        silence = R._Audio(bytes(48000 * 4 // 5), 48000, 1)
        self.compare(silence, "spline", glow=.7, trail=.8, stereo=True, fps=30)
        self.compare(self.audio(channels=1), "bars", stereo=True, fps=30, bars=32)

    def test_render_multiplexes_and_cleans_up_on_cancellation(self):
        audio = self.audio()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "render.webm"
            args = (self.pixels, self.width, self.height, audio.data.tobytes(), audio.rate, 2, path)
            options = dict(device=self.device, style="dots", codec="vp9", audio_codec="opus", container="webm",
                           fps=30, start=.05, duration=.25, metadata={"title": "Torch dots"})
            count = R.render(*args, **options)
            with av.open(str(path)) as result:
                self.assertEqual(result.metadata["title"], "Torch dots")
                self.assertEqual(len(list(result.decode(video=0))), count)
                self.assertEqual(result.streams.audio[0].codec_context.name, "opus")
            previous = path.read_bytes()

            def cancel(current, total):
                if current > total // 2:
                    raise RuntimeError("cancelled")

            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                R.render(*args, **options, on_frame=cancel)
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(list(Path(folder).iterdir()), [path])
