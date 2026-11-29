"""Real torch renderer and codec tests: no FFmpeg/FFprobe executable is required."""
import importlib
import json
import math
import os
import stat
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import av
import torch
import numpy as np
# Windows/Python 3.10 may run an OS probe while importing these helpers.
# Import before setUp blocks subprocesses during renderer execution.
import numpy.testing as npt

from test_nodes import package

R = importlib.import_module(package.__name__ + ".render")
T = R.torch_render


def setUpModule():
    global previous_threads
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(4, previous_threads))


def tearDownModule():
    torch.set_num_threads(previous_threads)


def grid(style, width, height, dot=17, bars=64):
    _, inner, columns, _, margin = T._band_geometry(style, width, dot, bars)
    return T.Band(style, inner, height, 0, inner, columns, dot, 2, margin, torch.device("cpu")).grid.numpy()


def raw_frames(pixels, width, height, audio, style, band, dot, fps, gain=1.3, color="#9750c4",
               glow=0, trail=0, vignette=0, stereo=False, gap=0):
    frames = int(len(audio) / audio.rate * fps)
    for planes in T.render_frames(pixels, width, height, audio.data, audio.rate, av.AudioLayout(audio.layout),
                                  style, band, dot, fps, gain, color, glow, trail, vignette,
                                  0, 0, stereo, gap, 2, 64, "cpu", frames, None):
        yield R._video_frame(planes, width, height).to_ndarray(format="rgb24")


def spline(heights, width, height, thickness=2):
    return T._spline(torch.as_tensor(heights)[None], width, height, thickness)[0].numpy()


def tone(seconds=1, rate=48000, channels=1):
    t = np.arange(round(seconds * rate)) / rate
    return np.stack([.2 * np.sin(2 * math.pi * (110 + 440*c) * t) for c in range(channels)], axis=1).astype("<f4")


def audio_samples(path):
    with av.open(str(path)) as source:
        stream = source.streams.audio[0]
        channels = len(stream.layout.channels)
        resampler = av.AudioResampler(format="flt", layout=stream.layout.name, rate=stream.sample_rate)
        chunks = [p.to_ndarray().reshape(-1, channels)
                  for frame in source.decode(audio=0) for p in resampler.resample(frame)]
        chunks += [p.to_ndarray().reshape(-1, channels) for p in resampler.resample(None)]
        return np.concatenate(chunks, axis=0)


class DependencyTest(unittest.TestCase):
    def test_missing_selected_encoder(self):
        real = av.Codec

        def codec(name, mode):
            if name == "libx265":
                raise ValueError("unavailable")
            self.assertIn(name, ("libx264", "aac"))
            return real(name, mode)

        with patch.object(av, "Codec", side_effect=codec):
            R.check_encoders("h264", "aac")
            with self.assertRaisesRegex(RuntimeError, "encoders: libx265"):
                R.check_encoders("h265", "aac")


class RenderTest(unittest.TestCase):
    def setUp(self):
        # A regression to subprocess rendering fails, even when FFmpeg happens to be installed.
        self.process_guard = patch.object(subprocess, "Popen", side_effect=AssertionError("external process"))
        self.process_guard.start()
        self.addCleanup(self.process_guard.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)

    def render(self, filename="video.mp4", width=640, height=144, data=None, rate=48000, **opts):
        data = tone() if data is None else data
        path = self.directory / filename
        written = R.render(bytes([180, 180, 180]) * width * height, width, height,
                           data.tobytes(), rate, data.shape[1], path,
                           **{"codec": "h264", "fps": 30, **opts})
        return path, written

    def test_only_hex_colors_are_accepted(self):
        for color in ("#9750c4", "0x9750C4", "9750c4", "#9750c480", "0x9750c480", "9750c480"):
            with self.subTest(color=color):
                self.render(color=color, data=tone(.05))
        for color in ("red", "random", "#abc", "9750c4zz", "#9750c4zz"):
            with self.subTest(color=color), self.assertRaisesRegex(ValueError, "#RRGGBB"):
                self.render(color=color)

    def test_vp9_opus_containers_metadata_and_seeking(self):
        for container in R.CONTAINERS:
            for style in R.STYLES:
                with self.subTest(container=container, style=style):
                    path, count = self.render(filename=f"vp9.{container}", codec="vp9",
                                              container=container, audio_codec="opus", style=style,
                                              vp9_crf=32, metadata={"workflow": '{"nodes": []}', "title": "Web video"})
                    with av.open(str(path)) as source:
                        self.assertEqual(source.streams.video[0].codec_context.name, "vp9")
                        self.assertEqual(source.streams.audio[0].codec_context.name, "opus")
                        self.assertEqual(sum(1 for _ in source.decode(video=0)), count)
                        tags = {k.lower(): v for k, v in source.metadata.items()}
                        self.assertEqual(json.loads(tags["workflow"]), {"nodes": []})
                        self.assertEqual(tags["title"], "Web video")
                    self.assertGreater(len(audio_samples(path)), 45000)
                    with av.open(str(path)) as source:
                        source.seek(av.time_base // 2)
                        self.assertTrue(list(source.decode(video=0)))
                    if container == "webm":
                        data = path.read_bytes()
                        self.assertLess(data.rindex(bytes.fromhex("1c53bb6b")), data.index(bytes.fromhex("1f43b675")))

    def test_invalid_webm_combinations_fail_before_writing(self):
        for codec, audio in (("h264", "opus"), ("h265", "opus"), ("vp9", "flac"), ("vp9", "aac")):
            with self.subTest(codec=codec, audio=audio), self.assertRaisesRegex(ValueError, "WebM requires"):
                self.render(container="webm", codec=codec, audio_codec=audio)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_styles_rates_codecs_metadata_and_progress(self):
        for style in R.STYLES:
            for fps in R.FRAME_RATES:
                for codec in R.AUDIO_CODECS:
                    with self.subTest(style=style, fps=fps, codec=codec):
                        progress = []
                        path, count = self.render(style=style, fps=fps, audio_codec=codec,
                                                  codec="h264" if fps == 30 else "h265",
                                                  metadata={"workflow": '{"test":true}'},
                                                  on_frame=lambda n, total: progress.append((n, total)))
                        self.assertEqual(count, fps)
                        with av.open(str(path)) as source:
                            v, a = source.streams.video[0], source.streams.audio[0]
                            self.assertEqual(v.average_rate, fps)
                            self.assertEqual(v.codec_context.name, "h264" if fps == 30 else "hevc")
                            self.assertEqual(a.codec_context.name, codec)
                            self.assertEqual(source.metadata["workflow"], '{"test":true}')
                            frames = list(source.decode(video=0))
                            self.assertEqual(len(frames), fps)
                            for n, frame in enumerate(frames):
                                self.assertAlmostEqual(float(frame.time), n / fps)
                        self.assertEqual(progress[-1][0], progress[-1][1])
                        self.assertEqual([p[0] for p in progress], sorted(p[0] for p in progress))
                        self.assertEqual(progress[-1][1] > fps, style != "(none)")

    def test_fades_and_unmodified_audio(self):
        data = tone(2, rate=8000)
        for fade_in, fade_out in ((0, 0), (.5, 0), (0, .5), (.5, .5), (3, 3)):
            with self.subTest(fade_in=fade_in, fade_out=fade_out):
                path, _ = self.render(width=64, height=48, rate=8000, data=data,
                                      style="(none)", crf=0, fade_in=fade_in, fade_out=fade_out)
                with av.open(str(path)) as source:
                    levels = [float(frame.to_ndarray(format="rgb24").mean()) for frame in source.decode(video=0)]
                self.assertEqual(len(levels), 60)
                self.assertAlmostEqual(levels[0], 0 if fade_in else 180, delta=3)
                if fade_out:
                    self.assertLess(levels[-1], 20)
                else:
                    self.assertAlmostEqual(levels[-1], 180, delta=3)
                if max(fade_in, fade_out) < 2:
                    self.assertAlmostEqual(levels[30], 180, delta=3)
                npt.assert_allclose(audio_samples(path), data, atol=1.2e-7)

    def test_trim_stereo_and_noninteger_duration(self):
        rate = 44100
        data = tone(2, rate, 2)
        start, duration = .137, .713
        path, frames = self.render(data=data, rate=rate, style="(none)", start=start, duration=duration)
        expected = data[round(start*rate):round(start*rate)+round(duration*rate)]
        self.assertEqual(frames, int(len(expected) / rate * 30))
        npt.assert_allclose(audio_samples(path), expected, atol=1.2e-7)
        with av.open(str(path)) as source:
            stream = source.streams.audio[0]
            self.assertAlmostEqual(float(stream.duration * stream.time_base), len(expected) / rate)

    def test_opus_resamples_44100_stereo_and_preserves_duration(self):
        path, _ = self.render(data=tone(1.013, 44100, 2), rate=44100, style="(none)", audio_codec="opus")
        with av.open(str(path)) as source:
            audio = source.streams.audio[0]
            self.assertEqual(audio.sample_rate, 48000)
            self.assertAlmostEqual(float(audio.duration * audio.time_base), 1.013, delta=1/48000)
            self.assertTrue(list(source.decode(audio=0)))

    def test_none_bypasses_spectrum_and_unused_controls(self):
        for style in ("none", "(none)"):
            with self.subTest(style=style), patch.object(T, "Spectrum", side_effect=AssertionError()):
                path, frames = self.render(width=16, height=16, style=style, fade_in=0, fade_out=0,
                                           color="unused", band_height=0, gain=99, dot=0)
                self.assertTrue(path.exists())
                self.assertEqual(frames, 30)

    def test_vignette_darkens_edges_and_zero_preserves_the_still(self):
        corners = []
        for strength in (0, .2, .4, 1):
            path, _ = self.render(style="(none)", data=tone(1), crf=0, vignette=strength, fade_in=0, fade_out=0)
            with av.open(str(path)) as source:
                frame = next(source.decode(video=0)).to_ndarray(format="rgb24")
            corners.append(float(frame[8, 8].mean()))
        self.assertAlmostEqual(corners[0], 180, delta=3)
        self.assertTrue(all(a > b for a, b in zip(corners, corners[1:])), corners)

    def test_vignette_preview_reference_matches_real_composition(self):
        fixture = json.loads((Path(__file__).parent / "vignette-reference.json").read_text())
        for case in fixture["cases"]:
            width, height, strength = case["width"], case["height"], case["strength"]
            with self.subTest(width=width, height=height, strength=strength):
                image = torch.full((height, width, 3), 200, dtype=torch.uint8)
                frame = T._vignette(image, strength).numpy()
                for point in case["points"]:
                    self.assertAlmostEqual(float(frame[point["y"], point["x"]].mean()),
                                           point["value"], delta=3)

    def test_gain_one_reaches_the_band_top_at_any_volume(self):
        rate, fps = 48000, 30
        t = np.arange(2*rate) / rate
        base = .5*np.sin(2*math.pi*110*t) + t/2*np.sin(2*math.pi*660*t)
        for style in ("bars", "dots"):
            for volume in (.0001, .05, .6):
                with self.subTest(style=style, volume=volume):
                    audio = R._Audio((volume*base).astype("<f4").tobytes(), rate, 1)
                    _, inner, columns, q, _ = T._band_geometry(style, 640, 12, 64)
                    spectrum = T.Spectrum(inner, columns, q, rate, fps, torch.device("cpu"))
                    power, = spectrum.analyse(audio.data, 2*fps, False, av.AudioLayout(audio.layout), None)
                    full = spectrum.full_scale(power, T.MEASURE_H)
                    self.assertEqual(spectrum.heights(power, full, T.MEASURE_H, T.MEASURE_H).max(), T.MEASURE_H)
                    smaller = spectrum.heights(power, full*.97**1.5, T.MEASURE_H, T.MEASURE_H).max() / T.MEASURE_H
                    self.assertGreater(smaller, .95)
                    self.assertLess(smaller, 1)

    def test_silence_normalization_and_subsecond_clips(self):
        for style in R.STYLES:
            for fps, seconds in ((30, .05), (60, .02), (60, .1)):
                with self.subTest(style=style, fps=fps, seconds=seconds):
                    _, count = self.render(data=tone(seconds), style=style, fps=fps)
                    self.assertEqual(count, int(seconds*fps))

    def test_band_height_glow_trail_and_color(self):
        data = tone(3)
        data[48000:] = 0
        audio = R._Audio(data.tobytes(), 48000, 1)
        def frames(style, glow=0, trail=0):
            return {n: frame for n, frame in enumerate(raw_frames(
                bytes([180]*3)*640*360, 640, 360, audio, style, 62, 12, 30,
                color="#ff0000", glow=glow, trail=trail)) if n in (15, 89) or 33 <= n < 45}
        for style in ("bars", "dots"):
            plain, glow, trail = frames(style), frames(style, glow=1), frames(style, trail=.8)
            self.assertTrue(np.any(plain[15][-65:] != 180))
            # FFmpeg pixel conversion can round 180 to 179 on macOS with PyAV 17.
            npt.assert_allclose(plain[15][:-73], 180, rtol=0, atol=1)
            self.assertGreater(np.abs(plain[15].astype(int)-glow[15]).max(), 0)
            self.assertGreater(max(np.abs(a.astype(int)-b).max() for a,b in ((plain[n], trail[n]) for n in range(33, 45))), 0)
            npt.assert_array_equal(plain[89], trail[89])

    def test_dot_grid_stays_clear_of_mask_cell_edges_in_both_axes(self):
        # Remainders in either dimension used to put mask boundaries through LEDs.
        for width, height, dot in ((572, 186, 17), (1280, 252, 17), (640, 62, 12), (576, 192, 12)):
            with self.subTest(width=width, height=height, dot=dot):
                pixels = grid("dots", width, height, dot)
                columns, rows = width // dot, height // dot
                self.assertGreater(pixels.max(), 0)
                # Include the outside edges: a remainder must not leave half an LED there.
                xs = np.clip(np.rint(np.arange(columns + 1) * width / columns - .5).astype(int), 0, width-1)
                ys = np.clip(np.rint(np.arange(rows + 1) * height / rows - .5).astype(int), 0, height-1)
                self.assertEqual(int(pixels[:, xs].max()), 0, "LED crosses a column boundary")
                self.assertEqual(int(pixels[ys, :].max()), 0, "LED crosses a row boundary")

    def test_dot_preview_reference_matches_rendered_grid(self):
        fixture = json.loads((Path(__file__).parent / "dots-reference.json").read_text())
        for case in fixture["cases"]:
            pixels = grid("dots", case["width"], case["height"], case["dot"])
            for x, y, expected in case["samples"]:
                self.assertAlmostEqual(int(pixels[y, x]), expected, delta=1)

    def test_spline_and_stereo_geometry_and_channel_separation(self):
        for style in ("bars", "dots", "spline"):
            for channels in (1, 2):
                with self.subTest(style=style, channels=channels):
                    data = tone(.6, channels=channels)
                    if channels == 2:
                        data[:, 1] = 0
                    audio = R._Audio(data.tobytes(), 48000, channels)
                    pixels = list(raw_frames(bytes(640*144*3), 640, 144, audio, style, 50,
                                             12, 30, color="#ffffff", stereo=True, gap=81))[10]
                    # Luma is independent per pixel; use it to avoid chroma sharing at the gap.
                    pixels = pixels.mean(axis=-1).round().astype(np.uint8)
                    self.assertGreater(pixels[:, :279].max(), 20)
                    self.assertEqual(pixels[:, 279:361].max(), 0)
                    if channels == 1:
                        npt.assert_array_equal(pixels[:, :279], pixels[:, -279:][:, ::-1])
                    elif style == "spline":
                        right = pixels[:, -279:]
                        self.assertGreater(right.max(), 20)
                        self.assertLessEqual(np.count_nonzero(right.max(axis=1)), 3)
                        self.assertGreater(np.count_nonzero(pixels[:, :279].max(axis=1)), 3)
                    else:
                        self.assertEqual(pixels[:, -279:].max(), 0)
                    path, count = self.render(data=data, style=style, stereo_mirror=True,
                                              stereo_gap=81, fade_in=0, fade_out=0)
                    self.assertEqual(count, 18)
                    npt.assert_allclose(audio_samples(path), data, atol=1.2e-7)

    def test_spline_silence_and_interpolation_bounds(self):
        silent = spline(np.zeros(64), 320, 50)
        self.assertTrue(np.all(silent[:, 1:-1].max(axis=0) > 0))
        self.assertEqual(silent[:-4].max(), 0)
        heights = np.arange(64) % 16
        curve = spline(heights, 320, 50)
        self.assertEqual(curve[:32].max(), 0)
        self.assertGreater(curve.max(), 0)
        with self.assertRaisesRegex(ValueError, "stereo_gap"):
            self.render(stereo_mirror=True, stereo_gap=500)

    def test_spline_zero_and_low_bands_stay_connected(self):
        for thickness in (1, 2, 8, 32):
            for heights in (np.zeros(64), np.arange(64) % 2,
                            np.where(np.arange(64) % 8 == 0, 30, 0)):
                curve = spline(heights, 640, 126, thickness)
                self.assertTrue(np.all(curve[:, 1:-1].max(axis=0) > 0))

    def test_spline_floor_and_thickness(self):
        for thickness in (1, 2, 8, 32):
            for level in (0, 1, 25, 126):
                curve = spline(np.full(64, level), 640, 126, thickness)
                self.assertGreater(curve.max(), 0)
                self.assertEqual(curve[0].max(), 0)
                self.assertEqual(curve[-1].max(), 0)
                self.assertEqual(curve[:, 0].max(), 0)
                self.assertEqual(curve[:, -1].max(), 0)
                column = curve[:, 320] / 255
                self.assertAlmostEqual(column.sum(), thickness, delta=.1)
        tiny = spline(np.full(64, 16), 128, 16, 32)
        self.assertEqual(tiny[0].max(), 0)
        self.assertEqual(tiny[-1].max(), 0)
        path, count = self.render(style="spline", line_thickness=8, gain=.25,
                                  stereo_mirror=True, stereo_gap=80)
        self.assertEqual(count, 30)
        for invalid in (0, 33, float("nan")):
            with self.assertRaisesRegex(ValueError, "line_thickness"):
                self.render(style="spline", line_thickness=invalid)

    def test_spline_glow_uses_the_thick_stroke_mask(self):
        def halo(thickness):
            mask = spline(np.zeros(64), 128, 128, thickness)
            return T._blur(torch.from_numpy(mask)[None])[0].numpy()

        thin, thick = halo(2), halo(8)
        self.assertGreater(thick.sum(), thin.sum())
        self.assertGreater(thick[116, 64], thin[116, 64])

    def test_bar_count_grid_measurement_and_stereo_render(self):
        for count in (8, 32, 64, 128, 256):
            with self.subTest(count=count):
                lit = grid("bars", 1028, 64, bars=count) > 127
                runs = int(lit[0]) + np.count_nonzero(~lit[:-1] & lit[1:])
                self.assertEqual(runs, count)
                for stereo in (False, True):
                    path, frames = self.render(width=1028, data=tone(.3), bar_count=count,
                                               stereo_mirror=stereo, stereo_gap=0)
                    self.assertTrue(path.exists())
                    self.assertEqual(frames, 9)
        for value in (0, 7, 257, 32.5, True):
            with self.assertRaisesRegex(ValueError, "bar_count"):
                self.render(bar_count=value)
        with self.assertRaisesRegex(ValueError, "pixels per spectrum"):
            self.render(bar_count=256, stereo_mirror=True)

    def test_bars_are_identical_whole_pixel_runs(self):
        def runs(row):
            edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
            starts, ends = edges[::2], edges[1::2]
            return ends - starts, starts[1:] - ends[:-1], starts[0], len(row) - ends[-1]

        for width, count, mirrored in [(400, 42, True), (560, 42, True), (400, 32, True), (400, 64, True),
                                       (400, 128, True), (640, 8, False), (640, 64, False), (1920, 64, False),
                                       (1028, 256, False), (514, 256, True), (130, 64, False)]:
            with self.subTest(width=width, count=count, mirrored=mirrored):
                left, spacing, bar, spare = T.bar_layout(width, count, mirrored)
                lit = T.Band("bars", width, 4, 0, width, count, 17, 2, 0, torch.device("cpu"),
                             mirrored=mirrored).grid.numpy() > 127
                bars, gaps, before, after = runs(lit)
                self.assertEqual(len(bars), count)
                self.assertEqual(set(bars), {bar})
                self.assertEqual(set(gaps), {spacing - bar})
                self.assertGreaterEqual(bar, spacing - bar)
                if spacing < 6:
                    self.assertEqual(spacing % 2, 0)
                if mirrored:
                    # Half a gap at the inner edge: the two halves meet one gap apart.
                    self.assertEqual(after, (spacing - bar + 1) // 2)
                    self.assertEqual((spacing - bar) % 2 if spacing >= 4 else 0, 0)
                else:
                    self.assertLessEqual(abs(before - after), 1)
                if width >= count * 8:
                    self.assertGreaterEqual(before if mirrored else min(before, after), T.BOTTOM_MARGIN)

    def test_optimize_size_only_downscales_until_bars_fill_the_band(self):
        self.assertEqual(T.fitted_size(800, 1028, 42, True, 0), (760, 976))
        for width, height, count, mirrored, gap in [(800, 1028, 42, True, 0), (1120, 1440, 42, True, 0),
                                                    (800, 1028, 64, True, 0), (1280, 720, 64, False, 0),
                                                    (1280, 720, 32, True, 13), (1000, 1000, 100, False, 0)]:
            with self.subTest(width=width, count=count, mirrored=mirrored, gap=gap):
                fitted = T.fitted_size(width, height, count, mirrored, gap)
                self.assertIsNotNone(fitted)
                fitted_width, fitted_height = fitted
                self.assertLess(fitted_width, width)
                self.assertGreaterEqual(fitted_width, width * (1 - T.FIT_LIMIT))
                self.assertEqual((fitted_width % 2, fitted_height % 2), (0, 0))
                self.assertLessEqual(abs(fitted_height / fitted_width - height / width), 2 / fitted_width)
                part = (fitted_width - gap) // 2 if mirrored else fitted_width
                self.assertLessEqual(T.bar_layout(part, count, mirrored)[3], 1)
                self.assertEqual(T.bar_layout(part, count, mirrored)[1:3],
                                 T.bar_layout((width - gap) // 2 if mirrored else width, count, mirrored)[1:3])
        # Too little spare width to be worth resampling, or more than the limit.
        self.assertIsNone(T.fitted_size(640, 360, 8, False, 0))
        self.assertIsNone(T.fitted_size(1920, 1080, 64, False, 0))
        self.assertIsNone(T.fitted_size(800, 1028, 128, True, 0))

    def test_optimize_size_resizes_the_video_and_reports_it(self):
        for optimize, size in ((True, (760, 976)), (False, (800, 1028))):
            with self.subTest(optimize=optimize):
                report = {}
                path, _ = self.render(width=800, height=1028, data=tone(.2), bar_count=42, stereo_mirror=True,
                                      optimize_size=optimize, report=report)
                with av.open(str(path)) as source:
                    stream = source.streams.video[0]
                    self.assertEqual((stream.width, stream.height), size)
                self.assertEqual((report["width"], report["height"]), size)
                notes = [note for note in report["notes"] if "downscaled" in note]
                self.assertEqual(len(notes), int(optimize))
                text = R.format_report(report)
                if optimize:
                    self.assertGreater(report["downscale"], 0)
                    self.assertRegex(text, r"\n  Still downscale for optimize_size: \d+ ms\n")
                else:
                    self.assertIsNone(report["downscale"])
                    self.assertNotIn("Still downscale", text)
        report = {}
        self.render(width=640, height=360, data=tone(.2), optimize_size=True, style="dots", report=report)
        self.assertEqual((report["width"], report["height"]), (640, 360))

    def test_optimize_size_never_fits_a_still_into_failing_validation(self):
        # Fitting these would leave a stereo half under 128 px, or a band under 16 px.
        self.assertIsNone(T.fitted_size(256, 720, 8, True, 0))
        for width, height, mirrored in ((256, 720, True), (128, 44, False)):
            with self.subTest(width=width, height=height):
                report = {}
                self.render(width=width, height=height, data=tone(.1), bar_count=8, stereo_mirror=mirrored,
                            optimize_size=True, report=report)
                self.assertEqual((report["width"], report["height"]), (width, height))
                self.assertIsNone(report["downscale"])

    def test_thin_bars_are_rendered_with_a_warning(self):
        report = {}
        with self.assertLogs(R.LOG, "WARNING") as logs:
            self.render(width=800, height=144, data=tone(.2), bar_count=128, stereo_mirror=True, report=report)
        self.assertIn("Warning: too many bars for this width; they'll look uneven. Use 66 bars instead.", logs.output[0])
        self.assertEqual(report["notes"], [logs.records[0].args[0]])
        self.assertIn("\nNotes:\n  - Warning: too many bars for this width", R.format_report(report))
        # The most bars at 6 px spacing that also fill the band, with or without optimize_size.
        for width, height, mirrored, optimize, expected in [(800, 1028, True, True, 66), (800, 1028, True, False, 66),
                                                            (800, 1028, False, True, 132), (1280, 720, True, True, 106),
                                                            (1280, 720, False, True, 212)]:
            with self.subTest(width=width, mirrored=mirrored, optimize=optimize):
                count = T.suggested_bar_count(width, height, mirrored, 0, optimize)
                self.assertEqual(count, expected)
                part = width // 2 if mirrored else width
                spacing, spare = T.bar_layout(part, count, mirrored)[1::2]
                self.assertGreaterEqual(spacing, T.CLEAN_SPACING)
                self.assertTrue(spare < T.FIT_MIN_SPARE or optimize and T.fitted_size(width, height, count, mirrored, 0))
                self.assertIsNone(R.thin_bars_warning(width, height, count, mirrored, 0, optimize))
        self.assertIsNotNone(R.thin_bars_warning(800, 1028, 67, True, 0, True))
        # No clean count fits: ask for a wider image instead of repeating the count.
        self.assertIsNone(T.suggested_bar_count(18, 720, False, 0, True))
        self.assertTrue(R.thin_bars_warning(18, 720, 8, False, 0, True).endswith("Use a wider image."))

    def test_quality_controls_and_legacy_override(self):
        for options, expected in [
            ({}, 18), ({"codec": "h264"}, 22),
            ({"codec": "h264", "h264_crf": 20, "h265_crf": 16}, 20),
            ({"codec": "h265", "h264_crf": 20, "h265_crf": 16}, 16),
            ({"codec": "h264", "crf": 0}, 0), ({"codec": "h265", "crf": 25}, 25),
        ]:
            with self.subTest(options=options), patch.object(R, "_streams", wraps=R._streams) as streams:
                self.render(width=16, height=16, style="(none)", data=tone(.1), **{"codec": "h265", **options})
                self.assertEqual(streams.call_args.args[5], expected)
        for options, expected in [
            ({"audio_codec": "aac"}, 192),
            ({"audio_codec": "aac", "aac_bitrate": 256, "audio_bitrate": 64}, 256),
            ({"audio_codec": "opus", "aac_bitrate": 256}, 192),
        ]:
            with self.subTest(options=options), patch.object(R, "_streams", wraps=R._streams) as streams:
                self.render(width=16, height=16, style="(none)", data=tone(.1), **options)
                self.assertEqual(streams.call_args.args[7], expected)

    def test_report_breaks_down_the_render(self):
        report = {}
        path, count = self.render(style="bars", data=tone(.5), report=report, audio_codec="aac")
        self.assertEqual((report["frames"], report["device"], report["encoder"], report["fallbacks"]),
                         (count, "cpu", "libx264", []))
        self.assertEqual(report["output_bytes"], path.stat().st_size)
        steps = ("before", "analysis", "waiting", "handoff", "video", "audio", "finish")
        self.assertTrue(all(report[key] >= 0 for key in steps + ("composition", "cpu_time")))
        self.assertGreater(report["video"], 0)
        self.assertLessEqual(sum(report[key] for key in steps), report["total"] + 1e-6)
        text = R.format_report(report)
        self.assertTrue(text.startswith(f"Output: {count} frames (0.5 s) at 640x144, 30 fps, bars; "
                                        "h264 CRF 22 + aac 192 kbps in mp4; "))
        for line in ("Audio: 0.5 s at 48000 Hz, 1 channels", "Renderer: cpu",
                     "Encoder: libx264 (veryfast preset, frame threads)", "cores busy on average",
                     "Software: torch ", "x realtime", "  Spectrum analysis and level measurement: ",
                     "  Waiting for rendered frames: ", "  Video encoding and muxing: ",
                     "  Frame rendering busy time (included in waiting above): ", "Fallbacks: none"):
            self.assertIn(line, text)

    def test_cpu_quota_is_read_from_the_cgroup(self):
        from unittest.mock import mock_open
        for content, expected in [("200000 100000\n", 2.0), ("150000 100000\n", 1.5), ("max 100000\n", None)]:
            with self.subTest(content=content), patch("builtins.open", mock_open(read_data=content)):
                self.assertEqual(R._cpu_quota(), expected)
        with patch("builtins.open", side_effect=OSError):
            self.assertIsNone(R._cpu_quota())
        self.assertEqual(R._cpu_text({"cpus": 16, "cpu_quota": 1.5}), "16 CPUs available, quota 1.5 CPUs")
        self.assertEqual(R._cpu_text({"cpus": 16, "cpu_quota": None}), "16 CPUs available, no CPU quota")

    def test_h264_uses_frame_threads(self):
        # x264 records its settings in the stream; slice threading would show sliced_threads=1.
        path, _ = self.render(style="(none)", data=tone(.2))
        self.assertIn(b"sliced_threads=0", path.read_bytes())

    def test_nvenc_is_only_probed_for_nvidia_h264_and_h265(self):
        cuda = torch.device("cuda")
        with patch.dict(R._NVENC_FAILURES, clear=True):
            with patch.object(R.torch.version, "cuda", None):
                self.assertIsNone(R._nvenc_encoder("h264", 22, 64, 64, 30, cuda))
            with patch.object(R.torch.version, "cuda", "12.4"):
                for codec, quality, device in [("vp9", 20, cuda), ("h264", 0, cuda),
                                               ("h264", 22, torch.device("cpu"))]:
                    self.assertIsNone(R._nvenc_encoder(codec, quality, 64, 64, 30, device))
            self.assertEqual(R._NVENC_FAILURES, {})

    def test_unavailable_nvenc_warns_once_and_uses_software(self):
        cuda = torch.device("cuda")
        with patch.object(R.torch.version, "cuda", "12.4"), patch.dict(R._NVENC_FAILURES, clear=True), \
                patch.dict(R.NVENC_ENCODERS, {"h264": "missing_nvenc"}):
            with self.assertLogs(R.LOG, "WARNING") as logs:
                self.assertIsNone(R._nvenc_encoder("h264", 22, 64, 64, 30, cuda))
            self.assertIn("missing_nvenc is unavailable for 64x64", logs.output[0])
            with self.assertNoLogs(R.LOG, "WARNING"):
                self.assertIsNone(R._nvenc_encoder("h264", 22, 64, 64, 30, cuda))

    def test_nvenc_failure_while_encoding_retries_in_software(self):
        encoders, original = [], R._streams

        def streams(*args):
            encoders.append(args[-1])
            if args[-1] is not None:
                raise av.error.FFmpegError(-1, "NVENC session failed")
            return original(*args)

        report = {}
        with patch.dict(R._NVENC_FAILURES, clear=True), \
                patch.object(R, "_nvenc_encoder", return_value="h264_nvenc"), \
                patch.object(R, "_streams", side_effect=streams), self.assertLogs(R.LOG, "INFO") as logs:
            path, count = self.render(style="(none)", data=tone(.2), report=report)
        self.assertEqual(encoders, ["h264_nvenc", None])
        self.assertEqual((report["encoder"], report["device"], report["frames"]), ("libx264", "cpu", count))
        self.assertEqual(report["fallbacks"],
                         ["h264_nvenc failed while encoding, encoded again with libx264: "
                          f"{av.error.FFmpegError(-1, 'NVENC session failed')}"])
        text = R.format_report(report)
        self.assertIn("Encoder: libx264", text)
        self.assertIn("  - h264_nvenc failed while encoding", text)
        self.assertTrue(any("h264_nvenc is unavailable" in line and "NVENC session failed" in line
                            for line in logs.output))
        self.assertTrue(any(f"{count} frames at 640x144 rendered on cpu, encoded with libx264" in line
                            for line in logs.output))
        self.assertFalse(list(self.directory.glob(".audio-viz-*")))
        with av.open(str(path)) as source:
            self.assertEqual(len(list(source.decode(video=0))), count)

    def test_large_metadata_unicode_filename_and_post_fade_keyframe(self):
        metadata = {"workflow": '{"payload":"' + "x"*524288 + '"}', "prompt": "音楽 café\n#=;\\",
                    "title": "Neon Lane", "lyrics": "[verse]\nネオン"}
        for codec in R.CODECS:
            path, _ = self.render(filename="音楽 café [test].mp4", codec=codec, style="(none)",
                                  data=tone(2), fps=60, fade_in=.5, fade_out=0, metadata=metadata)
            with av.open(str(path)) as source:
                self.assertEqual(source.metadata["workflow"], metadata["workflow"])
                self.assertEqual(source.metadata["prompt"], metadata["prompt"])
                self.assertEqual(source.metadata["title"], "Neon Lane")
                self.assertEqual(source.metadata["lyrics"], "[verse]\nネオン")
                frames = list(source.decode(video=0))
                self.assertTrue(frames[31].key_frame)
                if codec == "h265":
                    self.assertEqual(source.streams.video[0].codec_context.codec_tag, "hvc1")

    def test_cleanup_on_cancel_and_encoder_failure_preserves_existing_output(self):
        class Cancelled(BaseException):
            pass
        path = self.directory / "video.mp4"
        path.write_bytes(b"existing")
        def interrupt(n, total):
            if n > 5:
                raise Cancelled()
        with self.assertRaises(Cancelled):
            self.render(style="(none)", on_frame=interrupt)
        self.assertEqual(path.read_bytes(), b"existing")
        self.assertFalse(list(self.directory.glob(".audio-viz-*")))
        with patch.object(R, "_streams", side_effect=RuntimeError("encoder failure")):
            with self.assertRaisesRegex(RuntimeError, "encoder failure"):
                self.render(style="(none)")
        self.assertEqual(path.read_bytes(), b"existing")
        self.assertFalse(list(self.directory.glob(".audio-viz-*")))

    @unittest.skipIf(os.name == "nt", "POSIX umask semantics")
    def test_output_permissions_follow_umask(self):
        previous = os.umask(0o027)
        try:
            path, _ = self.render(width=16, height=16, style="(none)", data=tone(.1))
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o640)
        finally:
            os.umask(previous)

    def test_eight_channel_audio_in_all_styles_and_codecs(self):
        data = tone(.2, channels=8)
        for style in R.STYLES:
            for codec in R.AUDIO_CODECS:
                with self.subTest(style=style, audio_codec=codec):
                    path, count = self.render(data=data, style=style, audio_codec=codec,
                                              fade_in=0, fade_out=0)
                    self.assertEqual(count, 6)
                    with av.open(str(path)) as source:
                        self.assertEqual(source.streams.audio[0].layout.name, "7.1")
                        self.assertTrue(list(source.decode(audio=0)))
                    if codec == "flac":
                        npt.assert_allclose(audio_samples(path), data, atol=1.2e-7)

    def test_measurement_cancellation_does_not_create_an_output(self):
        def interrupt(n, total):
            if n:
                raise InterruptedError()
        with self.assertRaises(InterruptedError):
            self.render(on_frame=interrupt)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_invalid_inputs_fail_without_creating_an_output(self):
        for options, message in [
            ({"vignette": float("nan")}, "vignette"),
            ({"fade_in": 3.1}, "fade_in"), ({"fade_out": float("inf")}, "fade_out"),
            ({"band_height": .1}, "too low"), ({"band_height": .16, "style": "dots", "dot": 40}, "too low"),
            ({"gain": 12}, "0.25 to 2.0"), ({"band_height": 16}, "0.1 to 0.9"),
            ({"fps": 24}, "frame rate"), ({"start": -1}, "start"),
            ({"duration": float("nan")}, "duration"), ({"start": 2}, "past the end"),
            ({"duration": .001}, "shorter than one"), ({"crf": 52}, "CRF"),
        ]:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                self.render(**options)
        self.assertEqual(list(self.directory.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
