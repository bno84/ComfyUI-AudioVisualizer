"""Real library-filter and codec tests: no FFmpeg/FFprobe executable is required."""
import importlib.util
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
import numpy as np
# Windows/Python 3.10 may run an OS probe while importing these helpers.
# Import before setUp blocks subprocesses during renderer execution.
import numpy.testing as npt

spec = importlib.util.spec_from_file_location("visualizer_render", Path(__file__).resolve().parents[1] / "render.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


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
    def test_missing_selected_encoder_and_filter(self):
        real = av.Codec
        def codec(name, mode):
            if name == "libx265":
                raise ValueError("unavailable")
            return real(name, mode)
        with patch.object(av, "Codec", side_effect=codec), \
                patch.object(av.filter, "filters_available", av.filter.filters_available - {"showcqt"}):
            with self.assertRaisesRegex(RuntimeError, "encoders: libx265; filters: showcqt"):
                R.check_features("h265", "aac", "bars")

    def test_none_needs_only_scene_filters_and_selected_encoders(self):
        real = av.Codec
        def codec(name, mode):
            self.assertIn(name, ("libx264", "aac"))
            return real(name, mode)
        with patch.object(av, "Codec", side_effect=codec), \
                patch.object(av.filter, "filters_available", R.SCENE_FILTERS):
            R.check_features("h264", "aac", "(none)")
            with self.assertRaisesRegex(RuntimeError, "filters: fade"):
                R.check_features("h264", "aac", "(none)", fade_in=1)
            with self.assertRaisesRegex(RuntimeError, "filters: vignette"):
                R.check_features("h264", "aac", "(none)", vignette=.2)

    def test_effect_and_backend_filter_requirements(self):
        available = av.filter.filters_available - {"gblur", "split"}
        with patch.object(av.filter, "filters_available", available):
            R.check_features("h264", "aac", "bars")
            with self.assertRaisesRegex(RuntimeError, "filters: gblur, split"):
                R.check_features("h264", "aac", "bars", glow=.5)
        with patch.object(av.filter, "filters_available", set()):
            R.check_features("h264", "aac", "bars", vignette=.5, glow=.5, torch_path=True)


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
            with self.subTest(style=style), patch.object(R, "full_scale", side_effect=AssertionError()), \
                    patch.object(R, "_spectrum", side_effect=AssertionError()), \
                    patch.object(av.filter, "filters_available", R.SCENE_FILTERS):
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
                audio = R._Audio(bytes(4800*4), 48000, 1)
                graph, sink, source = R._composition(bytes([200]*3)*width*height, width, height,
                                                     audio, "(none)", 0, 17, 60, 1,
                                                     "#9750c4", 0, 0, strength, 0, 0)
                frame = R._Feed(audio, source).read(sink).to_ndarray(format="rgb24")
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
                    full = R.full_scale(audio, style, 640, 12, fps, 2*fps)
                    self.assertEqual(R._peak(audio, style, 640, 12, fps, full, 2*fps, None), 1)
                    smaller = R._peak(audio, style, 640, 12, fps, full*.97**1.5, 2*fps, None)
                    self.assertGreater(smaller, .95)
                    self.assertLess(smaller, 1)

    def test_silence_normalization_and_subsecond_clips(self):
        audio = R._Audio(bytes(4800*4), 48000, 1)
        for style in ("bars", "dots"):
            self.assertEqual(R.full_scale(audio, style, 640, 12, 60, 6), 1)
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
            graph, sink, source = R._composition(bytes([180]*3)*640*360, 640, 360,
                                                 audio, style, 62, 12, 30, 64, "#ff0000",
                                                 glow, trail, 0, 0, 0)
            feed = R._Feed(audio, source)
            selected = {}
            for n in range(90):
                frame = feed.read(sink)
                if n in (15, 89) or 33 <= n < 45:
                    selected[n] = frame.to_ndarray(format="rgb24")
            return selected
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
                _, _, _, grid, columns = R._spectrum("dots", width, height, dot, 30, 1)
                rows = height // dot
                graph = av.filter.Graph()
                source = graph.add("color", f"black:s={width}x{height}:r=30")
                end = R._chain(graph, source, ("format", "gray"), ("geq", grid))
                sink = graph.add("buffersink")
                end.link_to(sink)
                graph.configure()
                pixels = sink.pull().to_ndarray(format="gray")
                self.assertGreater(pixels.max(), 0)
                # Include the outside edges: a remainder must not leave half an LED there.
                xs = np.clip(np.rint(np.arange(columns + 1) * width / columns - .5).astype(int), 0, width-1)
                ys = np.clip(np.rint(np.arange(rows + 1) * height / rows - .5).astype(int), 0, height-1)
                self.assertEqual(int(pixels[:, xs].max()), 0, "LED crosses a column boundary")
                self.assertEqual(int(pixels[ys, :].max()), 0, "LED crosses a row boundary")

    def test_dot_preview_reference_matches_rendered_grid(self):
        fixture = json.loads((Path(__file__).parent / "dots-reference.json").read_text())
        for case in fixture["cases"]:
            _, width, _, grid, _ = R._spectrum("dots", case["width"], case["height"], case["dot"], 30, 1)
            graph = av.filter.Graph()
            source = graph.add("color", f"black:s={width}x{case['height']}:r=30")
            end = R._chain(graph, source, ("format", "gray"), ("geq", grid))
            sink = graph.add("buffersink")
            end.link_to(sink)
            graph.configure()
            pixels = sink.pull().to_ndarray(format="gray")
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
                    graph, sink, source = R._composition(bytes(640*144*3), 640, 144,
                        audio, style, 50, 12, 30, 64, "#ffffff", 0, 0, 0, 0, 0, True, 81)
                    feed = R._Feed(audio, source)
                    images = [feed.read(sink).to_ndarray(format="rgb24") for _ in range(18)]
                    pixels = images[10]
                    self.assertGreater(pixels[:, :279].max(), 20)
                    self.assertEqual(pixels[:, 279:361].max(), 0)
                    if channels == 1:
                        npt.assert_array_equal(pixels[:, :279], pixels[:, -279:][:, ::-1])
                    elif style == "spline":
                        right = pixels[:, -279:]
                        self.assertGreater(right.max(), 20)
                        self.assertLessEqual(np.count_nonzero(right.max(axis=(1, 2))), 3)
                        self.assertGreater(np.count_nonzero(pixels[:, :279].max(axis=(1, 2))), 3)
                    else:
                        self.assertEqual(pixels[:, -279:].max(), 0)
                    path, count = self.render(data=data, style=style, stereo_mirror=True,
                                              stereo_gap=81, fade_in=0, fade_out=0)
                    self.assertEqual(count, 18)
                    npt.assert_allclose(audio_samples(path), data, atol=1.2e-7)

    def test_spline_silence_and_interpolation_bounds(self):
        silent = R._spline_mask(np.zeros((50, 64), np.uint8), 320, 50)
        self.assertTrue(np.all(silent[:, 1:-1].max(axis=0) > 0))
        self.assertEqual(silent[:-4].max(), 0)
        heights = np.arange(64) % 16
        mask = (np.arange(50)[:, None] >= 50-heights).astype(np.uint8)*255
        curve = R._spline_mask(mask, 320, 50)
        self.assertEqual(curve[:32].max(), 0)
        self.assertGreater(curve.max(), 0)
        with self.assertRaisesRegex(ValueError, "stereo_gap"):
            self.render(stereo_mirror=True, stereo_gap=500)

    def test_spline_zero_and_low_bands_stay_connected(self):
        for thickness in (1, 2, 8, 32):
            for heights in (np.zeros(64), np.arange(64) % 2,
                            np.where(np.arange(64) % 8 == 0, 30, 0)):
                mask = (np.arange(126)[:, None] >= 126-heights).astype(np.uint8)*255
                curve = R._spline_mask(mask, 640, 126, thickness)
                self.assertTrue(np.all(curve[:, 1:-1].max(axis=0) > 0))

    def test_spline_floor_and_thickness(self):
        for thickness in (1, 2, 8, 32):
            for level in (0, 1, 25, 126):
                mask = np.zeros((126, 64), np.uint8)
                mask[-level:] = 255
                curve = R._spline_mask(mask, 640, 126, thickness)
                self.assertGreater(curve.max(), 0)
                self.assertEqual(curve[0].max(), 0)
                self.assertEqual(curve[-1].max(), 0)
                self.assertEqual(curve[:, 0].max(), 0)
                self.assertEqual(curve[:, -1].max(), 0)
                column = curve[:, 320] / 255
                self.assertAlmostEqual(column.sum(), thickness, delta=.1)
        tiny = R._spline_mask(np.full((16, 64), 255, np.uint8), 128, 16, 32)
        self.assertEqual(tiny[0].max(), 0)
        self.assertEqual(tiny[-1].max(), 0)
        path, count = self.render(style="spline", line_thickness=8, gain=.25,
                                  stereo_mirror=True, stereo_gap=80)
        self.assertEqual(count, 30)
        for invalid in (0, 33, float("nan")):
            with self.assertRaisesRegex(ValueError, "line_thickness"):
                self.render(style="spline", line_thickness=invalid)

    def test_stroke_width_is_perpendicular_to_horizontal_vertical_and_diagonal_lines(self):
        horizontal = R._stroke_polyline(np.array([[20, 64], [108, 64]]), 128, 128, 8)
        vertical = R._stroke_polyline(np.array([[64, 20], [64, 108]]), 128, 128, 8)
        npt.assert_array_equal(horizontal, vertical.T)
        offsets = np.linspace(-12, 12, 2401)
        for slope in (0, 1, 4, 20):
            direction = np.array([1., slope])
            direction /= np.linalg.norm(direction)
            normal = np.array([-direction[1], direction[0]])
            points = np.array([64-direction*50, 64+direction*50])
            for thickness in (2, 8, 16):
                mask = R._stroke_polyline(points, 128, 128, thickness) / 255
                xy = 64 + offsets[:, None]*normal
                # Bilinear samples across the normal, away from the caps.
                x, y = xy[:, 0], xy[:, 1]
                ix, iy = x.astype(int), y.astype(int)
                fx, fy = x-ix, y-iy
                coverage = ((1-fx)*(1-fy)*mask[iy, ix] + fx*(1-fy)*mask[iy, ix+1]
                            + (1-fx)*fy*mask[iy+1, ix] + fx*fy*mask[iy+1, ix+1])
                self.assertAlmostEqual(np.trapezoid(coverage, offsets), thickness, delta=.35)

    def test_spline_glow_uses_the_thick_stroke_mask(self):
        def halo(thickness):
            mask = R._stroke_polyline(np.array([[20, 64], [108, 64]]), 128, 128, thickness)
            frame = av.VideoFrame.from_ndarray(mask, format="gray")
            frame.time_base = R.Fraction(1, 30)
            graph = av.filter.Graph()
            source = graph.add_buffer(template=frame)
            end = R._chain(graph, source, ("gblur", "sigma=5"))
            sink = graph.add("buffersink")
            end.link_to(sink)
            graph.configure()
            source.push(frame)
            return sink.pull().to_ndarray(format="gray")
        thin, thick = halo(2), halo(8)
        self.assertGreater(thick.sum(), thin.sum())
        self.assertGreater(thick[54, 64], thin[54, 64])

    def test_spline_preview_reference_matches_renderer(self):
        fixture = json.loads((Path(__file__).parent / "spline-reference.json").read_text())
        for case in fixture["cases"]:
            heights = np.array(case["heights"])
            mask = (np.arange(case["height"])[:, None] >= case["height"]-heights).astype(np.uint8)*255
            with patch.object(R, "_stroke_polyline", return_value=None) as stroke:
                R._spline_mask(mask, case["width"], case["height"], case["thickness"])
            npt.assert_allclose(stroke.call_args.args[0][case["indices"]], case["points"], atol=1e-9)

    def test_bar_count_grid_measurement_and_stereo_render(self):
        for count in (8, 32, 64, 128, 256):
            with self.subTest(count=count):
                _, width, _, grid, columns = R._spectrum("bars", 1028, 64, 17, 30, 1, bar_count=count)
                self.assertEqual(columns, count)
                graph = av.filter.Graph()
                source = graph.add("color", f"black:s={width}x64:r=30")
                end = R._chain(graph, source, ("format", "gray"), ("geq", grid))
                sink = graph.add("buffersink")
                end.link_to(sink)
                graph.configure()
                lit = sink.pull().to_ndarray(format="gray")[0] > 127
                runs = int(lit[0]) + np.count_nonzero(~lit[:-1] & lit[1:])
                self.assertEqual(runs, count)
                audio = R._Audio(tone(.3).tobytes(), 48000, 1)
                level = R.full_scale(audio, "bars", 514, 17, 30, 9, bar_count=count)
                self.assertEqual(R._peak(audio, "bars", 514, 17, 30, level, 9, None, bar_count=count), 1)
                for stereo in (False, True):
                    with patch.object(R, "_spectrum", wraps=R._spectrum) as spectrum:
                        path, frames = self.render(width=1028, data=tone(.3), bar_count=count,
                                                  stereo_mirror=stereo, stereo_gap=0)
                    self.assertTrue(path.exists())
                    self.assertEqual(frames, 9)
                    self.assertTrue(spectrum.call_args_list)
                    self.assertTrue(all(c.kwargs.get("bar_count") == count for c in spectrum.call_args_list))
        for value in (0, 7, 257, 32.5, True):
            with self.assertRaisesRegex(ValueError, "bar_count"):
                self.render(bar_count=value)
        with self.assertRaisesRegex(ValueError, "pixels per spectrum"):
            self.render(bar_count=256, stereo_mirror=True)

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
