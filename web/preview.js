import { app } from "../../scripts/app.js";

// A mock of the video's first seconds: the connected still with the render's
// vignette and band layout, and a made-up spectrum whose loudest bar is `gain`
// times the band height. It checks placement, not the audio.
const NODE = "AudioVisualizer";
const MAX_GAP = 6;         // torch_render.py: largest gap between bars
const BOTTOM_MARGIN = 3;   // torch_render.py: gap below the band
const PLACEHOLDER = [1280, 720];
const DEFAULT_BAR_COUNT = 71; // render.py
const CLEAN_SPACING = 6;   // torch_render.py: keeps bars at least 4 px wide for 4:2:0 video
const FIT_LIMIT = 0.1;     // torch_render.py: optimize_size removes at most this share of the width
const FIT_MIN_SPARE = 4;
const MIN_MIRRORED_HALF = 128; // torch_render.py
const MIN_BAND_H = 16;         // render.py

// Python's round(): ties go to the even integer.
function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 ? r - 1 : r;
}

// render._band_fits: whether a still this tall passes the band checks.
function bandFits(height, bandHeight) {
  const h = 2 * roundHalfEven((height * bandHeight) / 2);
  return h >= MIN_BAND_H && height >= h + BOTTOM_MARGIN;
}

// torch_render.bar_layout: identical whole-pixel bars across one spectrum.
function barGap(spacing, mirrored) {
  if (spacing < 4) return 1;
  if (mirrored) return Math.min(MAX_GAP, 2 * Math.floor((spacing + 4) / 8));
  return spacing >= 6 ? Math.min(MAX_GAP, Math.floor((spacing + 2) / 4)) : 1;
}

export function barLayout(width, count, mirrored) {
  for (let edge = BOTTOM_MARGIN; edge >= 0; edge--) {
    const avail = width - edge * (mirrored ? 1 : 2);
    for (let spacing = Math.floor((avail + MAX_GAP) / count); spacing > 1; spacing--) {
      if (spacing < 6 && spacing % 2) continue;
      const gap = barGap(spacing, mirrored);
      const used = count * spacing - gap + (mirrored ? Math.floor((gap + 1) / 2) : 0);
      if (used <= avail) {
        const left = mirrored ? width - used : Math.floor((width - used) / 2);
        return { left, spacing, bar: spacing - gap, spare: avail - used };
      }
    }
  }
  return null;
}

// torch_render.fitted_size: the downscaled size whose bars fill the band, or null.
export function fittedSize(width, height, count, mirrored, gap) {
  const part = mirrored ? Math.floor((width - gap) / 2) : width;
  const layout = barLayout(part, count, mirrored);
  if (!layout || layout.spare < FIT_MIN_SPARE) return null;
  const fitted = mirrored ? width - 2 * layout.spare : width - layout.spare + ((width - layout.spare) % 2);
  if (fitted === width || fitted < width * (1 - FIT_LIMIT)) return null;
  const fittedPart = mirrored ? Math.floor((fitted - gap) / 2) : fitted;
  if ((mirrored && fittedPart < MIN_MIRRORED_HALF) || fittedPart < 2 * count + 2) return null;
  return [fitted, Math.max(2, 2 * Math.floor((height * fitted) / width / 2 + 0.5))];
}

// torch_render.suggested_bar_count: the most bars that keep clean spacing and fill the band.
export function suggestedBarCount(width, height, mirrored, gap, optimize) {
  const part = mirrored ? Math.floor((width - gap) / 2) : width;
  let clean = null;
  for (let count = Math.min(256, Math.floor(part / CLEAN_SPACING)); count > 7; count--) {
    const layout = barLayout(part, count, mirrored);
    if (!layout || layout.spacing < CLEAN_SPACING) continue;
    clean ??= count;
    if (layout.spare < FIT_MIN_SPARE || (optimize && fittedSize(width, height, count, mirrored, gap))) return count;
  }
  return clean;
}

// render.thin_bars_warning: bars too thin for 4:2:0 video on this still, or null.
export function thinBarsWarning(width, height, count, mirrored, gap, optimize) {
  const part = mirrored ? Math.floor((width - gap) / 2) : width;
  const layout = barLayout(part, count, mirrored);
  if (!layout || layout.spacing >= CLEAN_SPACING) return null;
  const suggestion = suggestedBarCount(width, height, mirrored, gap, optimize);
  const advice = suggestion ? `Use ${suggestion} bars instead.` : "Use a wider image.";
  return `Warning: too many bars for this width; they'll look uneven. ${advice}`;
}

// The band in image pixels, as render.py lays it out.
export function bandLayout({ width, height, bandHeight, style, dot, barCount = DEFAULT_BAR_COUNT, mirrored = false }) {
  if (["(none)", "none"].includes(style)) return null;
  const h = 2 * roundHalfEven((height * bandHeight) / 2);   // render.py rounds like Python
  const y = height - h - BOTTOM_MARGIN;
  if (style === "bars") {
    // Bars span the whole spectrum width, which may be odd for a mirrored half.
    if (width < 2 * barCount + 2) return null;
    const { left, spacing, bar } = barLayout(width, barCount, mirrored);
    return { x: 0, y, w: width, h, columns: barCount, rows: 0, cell: spacing, left, bar };
  }
  width -= width % 2;
  if (style === "dots") {
    const columns = Math.floor(width / dot), rows = Math.floor(h / dot);
    return { x: 0, y, w: width, h, columns, rows, cell: width / columns, rowHeight: h / rows, radius: dot * 0.4 };
  }
  const columns = style === "bars" ? barCount : 64;
  return { x: 0, y, w: width, h, columns, rows: 0, cell: width / columns };
}

export const PREVIEW_CONTROLS = ["style", "band_height", "dot_spacing", "color", "glow", "gain", "vignette", "stereo_mirror", "stereo_gap", "line_thickness", "bar_count", "optimize_size"];

export function spectrumPanels(options, mirrored, gap) {
  if (!mirrored) return [{ band: bandLayout(options), origin: 0, direction: 1 }];
  const half = Math.floor((options.width - gap) / 2);
  if (half < MIN_MIRRORED_HALF) return []; // The renderer rejects this configuration.
  const band = bandLayout({ ...options, width: half, mirrored: true });
  return [{ band, origin: 0, direction: 1 }, { band, origin: options.width, direction: -1 }];
}

// The same shape-preserving cubic Hermite slopes as render.py's spline mask.
export function splineSegments(levels, width, height, lineThickness = 2) {
  lineThickness = Math.min(lineThickness, height - 2, width - 2);
  const inset = Math.min(lineThickness / 2 + .5, (height - 1) / 2, (width - 1) / 2);
  const floor = height - 1 - inset;
  // The renderer interpolates integer mask heights, not continuous levels.
  const values = levels.map(v => Math.round(Math.min(1, Math.max(0, v)) * height) / height * (height - 1 - 2 * inset));
  const delta = values.slice(1).map((v, i) => v - values[i]);
  const slopes = values.map((_, i) => {
    if (i === 0) return delta[0];
    if (i === values.length - 1) return delta.at(-1);
    const a = delta[i - 1], b = delta[i];
    return a * b > 0 ? 2 * a * b / (a + b) : 0;
  });
  const step = (width - 1 - 2 * inset) / (values.length - 1);
  return delta.map((_, i) => [inset + i * step, floor - values[i],
    inset + (i + 1/3) * step, floor - values[i] - slopes[i]/3,
    inset + (i + 2/3) * step, floor - values[i+1] + slopes[i+1]/3,
    inset + (i + 1) * step, floor - values[i+1]]);
}

// FFmpeg vf_vignette.c, default center/aspect and the renderer's PI/2 * strength.
// Its distance coordinates are truncated to integers before the cosine^4 falloff.
export function vignetteFactor(x, y, width, height, strength) {
  if (strength <= 0) return 1;
  const dx = Math.trunc(x - width / 2), dy = Math.trunc(y - height / 2);
  const radius = Math.hypot(dx, dy) / Math.hypot(width / 2, height / 2);
  if (radius > 1) return 0;
  return Math.cos((Math.PI / 2) * strength * radius) ** 4;
}

const vignetteMasks = new WeakMap();

function applyVignette(canvas, g, width, height, strength) {
  const key = JSON.stringify([canvas.width, canvas.height, width, height, strength]);
  let cached = vignetteMasks.get(canvas);
  if (cached?.key !== key) {
    const mask = document.createElement("canvas");
    mask.width = canvas.width;
    mask.height = canvas.height;
    const context = mask.getContext("2d");
    const rgba = context.createImageData(mask.width, mask.height);
    for (let y = 0; y < mask.height; y++) {
      // Map preview pixel centers to source-image coordinates, including portrait images.
      const sy = ((y + 0.5) * height) / mask.height - 0.5;
      for (let x = 0; x < mask.width; x++) {
        const sx = ((x + 0.5) * width) / mask.width - 0.5;
        rgba.data[(y * mask.width + x) * 4 + 3] =
          255 * (1 - vignetteFactor(sx, sy, width, height, strength));
      }
    }
    context.putImageData(rgba, 0, 0);
    cached = { key, mask };
    vignetteMasks.set(canvas, cached);
  }
  // Black source-over is RGB multiplication, matching the filter before spectrum composition.
  g.drawImage(cached.mask, 0, 0);
}

// A typical moment of a song at its loudest: one narrow note at full height
// over a bass bump near 60%, mids near 30% and a low treble tail.
// Normalized so the loudest column is exactly `gain`; above 1 it clips.
export function mockLevels(columns, gain) {
  const levels = Array.from({ length: columns }, (_, i) => {
    const f = columns > 1 ? i / (columns - 1) : 0;
    const bump = (center, width, size) => size * Math.exp(-(((f - center) / width) ** 2));
    return 0.05 + bump(0.03, 0.05, 0.6) + bump(0.4, 0.2, 0.25) + bump(0.15, 0.015, 0.95)
      + 0.06 * Math.sin(i * 1.7) ** 2 - 0.08 * f;
  });
  const loudest = Math.max(...levels);
  return levels.map((level) => (gain * Math.max(level, 0)) / loudest);
}

// The render uses the pack's default still when no image reaches the node:
// unconnected, or from a bypassed or muted source. Loaded on first use.
let fallback;
function defaultStill() {
  fallback ??= Object.assign(new Image(), { src: new URL("./default-still.png", import.meta.url).href });
  return fallback;
}

export function activeSource(node) {
  const slot = node.inputs?.findIndex((input) => input.name === "image");
  const source = slot >= 0 ? node.getInputNode?.(slot) : null;
  return source && !source.mode ? source : null;
}

function stillOf(node) {
  const source = activeSource(node);
  const image = source ? source.imgs?.[0] : defaultStill();
  return image?.complete && image.naturalWidth ? image : null;
}

function value(node, name) {
  return node.widgets?.find((w) => w.name === name)?.value;
}

// The rendered video's size: the still's, unless optimize_size downscales it for bars.
export function outputSize(node, still) {
  const [width, height] = still ? [still.naturalWidth + (still.naturalWidth % 2), still.naturalHeight + (still.naturalHeight % 2)] : PLACEHOLDER;
  if ((value(node, "style") ?? "bars") !== "bars" || !(value(node, "optimize_size") ?? true)) return [width, height, false];
  const mirrored = value(node, "stereo_mirror") ?? false;
  const fitted = fittedSize(width, height, value(node, "bar_count") ?? DEFAULT_BAR_COUNT, mirrored, mirrored ? value(node, "stereo_gap") ?? 0 : 0);
  // Like render.py: keep a still the band fits rather than fail validation.
  return fitted && bandFits(fitted[1], value(node, "band_height") ?? 0.35) ? [...fitted, true] : [width, height, false];
}

// The bar_count warning for the still, or null. optimize_size keeps the spacing.
export function barCountWarning(node, still) {
  if ((value(node, "style") ?? "bars") !== "bars") return null;
  const [width, height] = still ? [still.naturalWidth + (still.naturalWidth % 2), still.naturalHeight + (still.naturalHeight % 2)] : PLACEHOLDER;
  const mirrored = value(node, "stereo_mirror") ?? false;
  return thinBarsWarning(width, height, value(node, "bar_count") ?? DEFAULT_BAR_COUNT, mirrored,
    mirrored ? value(node, "stereo_gap") ?? 0 : 0, value(node, "optimize_size") ?? true);
}

function draw(canvas, node, still) {
  const [width, height] = outputSize(node, still);
  const style = value(node, "style") ?? "bars";
  const options = { width, height, style, bandHeight: value(node, "band_height") ?? 0.35, dot: value(node, "dot_spacing") ?? 17, barCount: value(node, "bar_count") ?? DEFAULT_BAR_COUNT };
  const panels = spectrumPanels(options, value(node, "stereo_mirror") ?? false, value(node, "stereo_gap") ?? 0);
  const band = panels[0]?.band;
  const scale = canvas.width / width;
  const g = canvas.getContext("2d");
  g.save();
  g.clearRect(0, 0, canvas.width, canvas.height);
  if (still) {
    g.drawImage(still, 0, 0, canvas.width, canvas.height);
  } else {
    g.fillStyle = "#222";
    g.fillRect(0, 0, canvas.width, canvas.height);
    g.fillStyle = "#888";
    g.font = `${Math.round(14 * devicePixelRatio)}px sans-serif`;
    g.textAlign = "center";
    g.fillText("Connect a Load Image node to preview your still", canvas.width / 2, canvas.height / 3);
  }
  const strength = value(node, "vignette") ?? 0;
  if (strength > 0) applyVignette(canvas, g, width, height, strength);

  if (!band) {
    g.restore();
    return { width, height, band: band ?? null, panels };
  }

  for (const { band, origin, direction } of panels) {
    g.save();
    g.translate(origin * scale, 0);
    g.scale(direction, 1);
    g.translate(band.x * scale, band.y * scale);
    g.scale(scale, scale);
    const color = value(node, "color") ?? "#9750c4";
    const glow = value(node, "glow") ?? 0;
    // FFmpeg blurs the mask at sigma=5, independent of halo opacity.
    // Canvas filters use canvas pixels, so scale the radius with the image.
    g.beginPath();
    g.rect(0, 0, band.w, band.h);
    g.clip();
    const paint = () => {
      g.fillStyle = color;
      const levels = mockLevels(band.columns, value(node, "gain") ?? 1.3);
      if (style === "spline") {
        g.strokeStyle = color;
        g.lineWidth = Math.min(value(node, "line_thickness") ?? 2, band.h - 2, band.w - 2);
        g.lineCap = "round";
        g.lineJoin = "round";
        g.beginPath();
        const segments = splineSegments(levels, band.w, band.h, g.lineWidth);
        g.moveTo(segments[0][0], segments[0][1]);
        for (const segment of segments) g.bezierCurveTo(...segment.slice(2));
        g.stroke();
      } else levels.forEach((level, column) => {
        const shown = Math.min(level, 1);
        if (style === "dots") {
          const lit = Math.round(shown * band.rows);
          for (let row = 0; row < lit; row++) {
            // geq uses pixel indices; Canvas uses pixel edges, so its centers
            // are half a pixel further along. Fade inward over one source pixel
            // to match render.py's clip(radius - distance, 0, 1) mask.
            const x = (column + 0.5) * band.cell;
            const y = band.h - (row + 0.5) * band.rowHeight;
            const edge = g.createRadialGradient(x, y, Math.max(0, band.radius - 1), x, y, band.radius);
            edge.addColorStop(0, color);
            edge.addColorStop(1, "transparent");
            g.fillStyle = edge;
            g.beginPath();
            g.arc(x, y, band.radius, 0, 2 * Math.PI);
            g.fill();
          }
        } else {
          const top = band.h * (1 - shown);
          g.fillRect(band.left + column * band.cell, top, band.bar, band.h - top);
        }
      });
    };
    if (glow > 0) {
      g.filter = `blur(${5 * scale}px)`;
      g.globalAlpha = glow;
      paint();
    }
    g.filter = "none";
    g.globalAlpha = 0.9;
    paint();
    g.restore();
  }
  g.restore();
  return { width, height, band: band ?? null, panels };
}

// Highlight bar_count and explain why in its tooltip; nothing is added to the
// node, so its layout does not change. The widget paints its own outline and
// background, so override those rather than drawing over it. Vue nodes show
// the tooltip only.
const WARNING_OUTLINE = "#ff8a00";
const WARNING_BACKGROUND = "#5a3200";

function markBarCount(node, warning) {
  const widget = node.widgets?.find((w) => w.name === "bar_count");
  if (!widget || (widget.audioVisualizerWarning ?? null) === warning) return;
  widget.audioVisualizerWarning = warning;
  if (warning) {
    widget.tooltip = warning;
    widget.getOutlineColor = () => WARNING_OUTLINE;
    Object.defineProperty(widget, "background_color", { value: WARNING_BACKGROUND, configurable: true, writable: true });
  } else {
    delete widget.tooltip;
    delete widget.getOutlineColor;
    delete widget.background_color;
  }
  node.setDirtyCanvas?.(true, false);
}

class Preview {
  constructor(node) {
    this.node = node;
    this.root = document.createElement("div");
    this.root.style.cssText = "width:100%;display:flex;flex-direction:column;gap:2px;";
    this.canvas = document.createElement("canvas");
    this.canvas.style.cssText = "width:100%;border-radius:4px;";
    this.caption = document.createElement("div");
    this.caption.style.cssText = "font:11px sans-serif;opacity:.7;text-align:center;";
    this.caption.textContent = "Mock spectrum";
    this.root.append(this.canvas, this.caption);
    this.aspect = PLACEHOLDER[1] / PLACEHOLDER[0];
    this.widget = node.addDOMWidget("preview", "preview", this.root, {
      serialize: false, hideInPanel: true, hideOnZoom: false,
      getMinHeight: () => Math.max(80, (this.node.size[0] - 20) * this.aspect + 18),
    });
    this.widget.serialize = false;
    // Vue nodes do not call onDrawForeground. Also notice changes to a
    // connected image after it finishes loading; update() skips unchanged state.
    this.refreshTimer = setInterval(() => {
      if (this.root.isConnected) this.update();
    }, 200);
  }

  // Both renderers share this check; repaint only when something changed.
  update() {
    const still = stillOf(this.node);
    const names = PREVIEW_CONTROLS;
    // clientWidth excludes ComfyUI's zoom transform. Render at twice the
    // larger of the layout and on-screen widths, including high-DPI displays.
    const displayedWidth = this.canvas.getBoundingClientRect().width;
    const width = Math.min(4096, Math.round(Math.max(this.canvas.clientWidth, displayedWidth) * devicePixelRatio * 2));
    const key = JSON.stringify([still?.src, width, names.map((n) => value(this.node, n))]);
    if (key === this.key || !width) return;
    this.key = key;
    const [outputWidth, outputHeight, fitted] = outputSize(this.node, still);
    const aspect = outputHeight / outputWidth;
    this.canvas.width = width;
    this.canvas.height = Math.round(width * aspect);
    draw(this.canvas, this.node, still);
    if (this.caption) this.caption.textContent = fitted
      ? `Mock spectrum · downscaled to ${outputWidth}×${outputHeight}`
      : "Mock spectrum";
    markBarCount(this.node, barCountWarning(this.node, still));
    if (aspect !== this.aspect) {
      this.aspect = aspect;
      this.node.setSize([this.node.size[0], this.node.computeSize()[1]]);
    }
  }
}

app.registerExtension({
  name: "bno84.AudioVisualizerPreview",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;
    const onRemoved = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function (...args) {
      clearInterval(this.audioVisualizerPreview?.refreshTimer);
      return onRemoved?.apply(this, args);
    };
    const onDrawForeground = nodeType.prototype.onDrawForeground;
    nodeType.prototype.onDrawForeground = function (...args) {
      const result = onDrawForeground?.apply(this, args);
      this.audioVisualizerPreview?.update();
      return result;
    };
  },
  nodeCreated(node) {
    if (node.comfyClass !== NODE) return;
    node.audioVisualizerPreview = new Preview(node);
  },
});
