# Audio Visualizer for ComfyUI

Turn a still image and audio into an MP4 or WebM with bars, dots or a smooth spline spectrum, or just the still image.
Insert your own image and use the mock preview to adjust the style.

![Node with visual style editor](docs/node-screenshot.png)

## Install

- **ComfyUI-Manager:** search for _Audio Visualizer_ (Registry ID
  `comfyui-audiovisualizer`) and install it.
- **comfy-cli:** `comfy node install comfyui-audiovisualizer`.
- **Manually:** `git clone https://github.com/bno84/ComfyUI-AudioVisualizer` into
  `ComfyUI/custom_nodes/`.

Then restart ComfyUI and refresh the browser. Requires ComfyUI 0.38.0 or
newer. It uses PyAV (av>=17), already required by that ComfyUI version, and
ComfyUI's torch and NumPy. PyAV uses its bundled FFmpeg libraries for encoding
and muxing. An FFmpeg executable is optional.

Manager installations install the pack's Python requirements automatically.
For a manual installation, install `requirements.txt` using the same Python
environment that runs ComfyUI. Standard PyAV wheels include FFmpeg libraries
for Windows, macOS and Linux; system or custom builds may have different
features. The node names any selected encoders missing from the PyAV build. Installing an `ffmpeg` executable
does not add features to PyAV's libraries. With conda or another managed
environment, use its package manager to manage PyAV/FFmpeg rather than
overlaying a pip installation; codec availability depends on that build.

## Use

Add **🎵 Audio visualizer video (still + spectrum)** from **audio/visualize**
and connect audio and, optionally, a still image. It saves to ComfyUI's output
folder and returns a `VIDEO`, with the workflow embedded in the file.

The **report** output is a text breakdown of the render: version, device,
encoder, any fallbacks, and the time spent on analysis, rendering and
encoding. Connect it to a text preview to see what a render cost, for example
on a hosted runner.

Without an image, it uses the pack's default still (1280×720). That includes a
connected Load Image that is bypassed or muted, so a workflow can ship one
ready to switch on without needing the file.

Optionally connect text to **title**, **artist**, **comment** and **lyrics**.
Each one connected and not empty is saved in the video's metadata. Some players,
such as Dragon Player, show the title; VLC does not.

- **Visualization:** (none) (still image + audio only), bars, dots, or spline, color, band height, gain, glow, and trails.
  Spectrum controls hide in (none) mode. Dot spacing appears in dots mode.
  Use hexadecimal colors in `#RRGGBB`, `0xRRGGBB` or `RRGGBB` format, optionally followed by two alpha digits.
- **Band height:** the spectrum band's share of the video height, 0.1–0.9
  (default 0.35).
- **Gain:** the height of the loudest moment. The audio is measured before
  rendering, so 1.0 makes the loudest bar or dot column just reach the top of
  the band, whatever the volume. The default 1.3 lets the loudest peaks clip;
  the range is 0.25–2.
- **Vignette:** edge darkening from 0 (off) to 1 (strongest). The default
  is 0 (off); 0.4 reproduces the original look. Workflows without this control
  also default to off; explicitly saved strengths are preserved.
  The preview uses the same edge-darkening falloff as the render.
- **Preview:** the node shows the connected still with the band at its height
  and a mock spectrum peaking at the chosen gain, to check placement before
  rendering. The spectrum shape is made up; only the real render uses the
  audio.
- **Fades:** visual fade-in and fade-out from/to black, each 0–3 seconds.
  Zero disables the fade. Defaults are 0.5 seconds in and 1 second out.
  Workflows saved before the fade controls keep 1.5 and 2.5 seconds. Fades are capped at the rendered duration
  for short clips and can overlap. Audio is unchanged.
- **Timing:** 30/60 FPS, start, and duration in seconds. Duration 0 uses the
  rest of the audio.
- **Codecs:** H.264 (default, CRF 22), H.265 (CRF 18), or VP9 (CRF 20, libvpx-vp9); FLAC (default), AAC
  (192 kbps), or Opus (192 kbps). H.264 uses the `veryfast` preset. VP9 uses
  the `good` deadline, `cpu-used=2`, and row multithreading. On NVIDIA GPUs,
  H.264 and H.265 encode with NVENC (preset `p4`, constant quality at the
  selected CRF); otherwise they use the software encoders. VP9 is always software.
- **Container:** MP4 (default, FastStart) or WebM. Choose VP9 + Opus for WebM;
  other combinations are rejected before rendering. WebM writes its seek index at the front.

The filename includes the style automatically, e.g.
`video/song_visualizer_bars_00001_.mp4`. Disable `enabled` to skip rendering.

Torch measures the constant-Q spectrum and composites 8-bit YUV 4:2:0 frames
in batches. The node uses the CUDA device selected by ComfyUI, including
ROCm, or uses the CPU. A recognized GPU backend error restarts the render
on the CPU. Before rendering, the node checks that NVENC can open at the
output size; when it can't, or fails while encoding, the node logs a warning
and encodes with x264 or x265 instead. Each render logs its device, encoder
and the time spent on analysis, rendering and encoding, as in the report output. For long or wide renders, torch recomputes the spectrum during
rendering when it would exceed the cache budget. The (none) style skips
spectrum analysis.

The renderer feeds bounded audio chunks and frames directly to the encoders,
without temporary raw image/audio files or a full-song image batch. The video
is published only after encoding closes successfully; cancellation removes
the temporary output. A hard process kill can leave a `.audio-viz-*`
file in the output folder; it can be deleted after that process has stopped.

Existing workflows retain their MP4 output and codec settings.
Opus in MP4 can expose encoder padding when decoded to raw samples,
although the recorded audio duration is preserved.

Workflows saved with 0.1 keep their settings, but gain resets to 1.3: it used
to be a raw volume. API prompts from 0.1 need `band_height` and a gain between
0.25 and 2.0.

## Mirrored stereo and spline graphs

Choose `spline` for an antialiased spectrum line with shape-preserving cubic
interpolation between 64 frequency bands. `line_thickness` sets the stroke width
in output-image pixels (1–32, default 2), with room reserved inside the band so
quiet lines and clipped peaks stay visible. Thickness is capped to fit very
small bands. Thickness is measured perpendicular to the curve, with round
joins and ends. Zero and quiet frequency bands stay connected along the
bottom baseline, including during silence. The mock reflects this control.
`bars` and `dots` remain available.

Enable `stereo_mirror` independently of the graph style. The left channel is
shown on the left, the right channel on the right, with bass at the outside
edges and treble toward the center. `stereo_gap` sets the center gap in pixels
(default 0); each half needs at least 128 pixels. Odd remaining widths add one
pixel to the gap. Mono repeats on both sides; multichannel audio uses front
left/right for visualization. Audio output retains every original channel.
Both halves share normalization to preserve their relative levels.

Glow blurs the complete stroke mask, so thicker lines create broader and
stronger halos. The blur radius stays fixed at sigma 5 output pixels;
`glow` controls the halo opacity.

Existing trail and glow controls apply to all styles. Their decay, blur and
color behavior are unchanged. Existing workflows default to mirroring off.

For `bars`, `bar_count` selects 8–256 bars (default 71, which fills the default 1280×720 still), per side when stereo
mirroring is enabled. Workflows saved before `bar_count` existed keep 64 bars. Each spectrum needs at least `2 * bar_count + 2` output
pixels of width. The mock uses the same count and spacing. Other styles keep
their existing frequency resolution.

Every bar has the same whole-pixel width, and so does every gap. The gap is
about a quarter of the bar spacing, from 1 to 6 pixels, so bars are always at
least as wide as their gaps. Spacing below 6 pixels is always even: with odd
spacing, every other bar would start on an odd pixel and lose color to 4:2:0
chroma subsampling. Mirrored spectra use even gaps and keep half a gap on each
side of the center, so the center gap matches the others. The outer margins
match the 3-pixel margin below the band; unused width adds to them.

`optimize_size` (on by default, shown for bars) downscales the still if needed,
so identical bars fill the band. Otherwise the leftover width becomes extra
outer margin. It removes at most 10% of the width, keeps the aspect ratio and
skips spare widths under 4 pixels. The output video
then has the fitted size, and the mock's caption shows it. Turn it off to keep
the still's size; the bars are then centered with wider outer margins.

Bars narrower than 4 pixels look uneven in 4:2:0 video, so the bar spacing should
be at least 6 pixels. Below that, the mock highlights `bar_count`, and its tooltip
suggests the most bars that keep that spacing and still fill the band. Renders
log the same warning and add it to the report.

Before 0.10.0, bars followed FFmpeg's `geq` grid with fractional spacing and a
fixed 6-pixel gap, so bar widths varied by a pixel. Bar heights still come from
the same analysis and match the former renderer.

## Tests

```sh
python3 -m pip install -r requirements.txt numpy torch
python3 -m unittest discover -s tests -v
node --test tests/*.mjs
```

Use ComfyUI's Python environment if it already provides torch. Render tests
use torch on the CPU and real PyAV encoders. They compare masks, band heights
and raw YUV with frozen references from the former FFmpeg renderer. Bar cases
read each bar's height from the FFmpeg masks and compare them in the current
layout; their frames are compared with `tests/bars-reference.npz`, frozen from
this renderer when the layout changed. The
fixtures use deterministic synthetic audio and an owner-generated glitch
electronic FLAC distributed under this repository’s MIT licence.
CI runs the same references on Linux, Windows and Apple Silicon, with minimum
and current PyAV coverage on Linux.
