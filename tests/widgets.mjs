import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import assert from 'node:assert/strict';

let extension;
globalThis.__audioVisualizerTestApp = { registerExtension(value) { extension = value; } };
const source = (await readFile(new URL('../web/widgets.js', import.meta.url), 'utf8'))
  .replace('import { app } from "../../scripts/app.js";', 'const app = globalThis.__audioVisualizerTestApp;');
await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
delete globalThis.__audioVisualizerTestApp;

const initial = {
  enabled: true, filename_prefix: 'video/song_visualizer', style: 'bars', bar_count: 71, line_thickness: 2, stereo_mirror: false, stereo_gap: 0, dot_spacing: 17,
  color: '#9750c4', band_height: 0.35, gain: 1.3, glow: 0, trail: 0, vignette: 0, fade_in: 0.5, fade_out: 1, fps: 60, start: 0, duration: 0,
  container: 'mp4', video_codec: 'h264', h265_crf: 18, h264_crf: 22, vp9_crf: 20, audio_codec: 'flac',
  aac_bitrate: 192, opus_bitrate: 192, crf: -1, optimize_size: true,
};
class Node {
  constructor() {
    this.widgets = Object.entries(initial).map(([name, value]) => ({ name, value, type: 'test' }));
    this.size = [400, 500];
    this.onNodeCreated();
  }
  addCustomWidget(widget) { this.widgets.push(widget); }
  computeSize() { return [400, 500]; }
  setSize(size) { this.size = size; }
  configure(data) { this.onConfigure(data); }
  serialize() {
    const data = { properties: {}, widgets_values: this.widgets.filter(w => w.serialize !== false).map(w => w.value) };
    this.onSerialize(data);
    return data;
  }
}
extension.beforeRegisterNodeDef(Node, { name: 'AudioVisualizer' });
const widget = (node, name) => node.widgets.find(w => w.name === name);
const values = node => Object.fromEntries(node.widgets.filter(w => w.serialize !== false).map(w => [w.name, w.value]));
const change = (node, name, value) => {
  widget(node, name).value = value;
  node.onWidgetChanged(name, value);
};

test('three unlabeled groups, with dot spacing and codec controls beside their selector', () => {
  const node = new Node();
  assert.deepEqual(node.widgets.filter(w => !w.hidden).map(w => w.name), [
    'enabled', 'filename_prefix', 'style', 'bar_count', 'optimize_size', 'stereo_mirror', 'color', 'band_height', 'gain', 'glow', 'trail', 'vignette', 'fade_in', 'fade_out',
    '__separator_fps', 'fps', 'start', 'duration', '__separator_container',
    'container', 'video_codec', 'h264_crf', 'audio_codec',
  ]);
  change(node, 'style', 'dots');
  assert.equal(widget(node, 'dot_spacing').hidden, undefined);
  assert.equal(widget(node, 'optimize_size').hidden, true);
  assert.ok(!widget(node, 'dot_spacing').hidden);
  change(node, 'audio_codec', 'aac');
  assert.equal(widget(node, 'aac_bitrate').value, 192);
  assert.equal(widget(node, 'aac_bitrate').hidden, undefined);
  change(node, 'aac_bitrate', 256);
  change(node, 'audio_codec', 'opus');
  assert.equal(widget(node, 'aac_bitrate').hidden, true);
  assert.equal(widget(node, 'opus_bitrate').value, 192);
  change(node, 'audio_codec', 'aac');
  assert.equal(widget(node, 'aac_bitrate').value, 256);
});

test('original positional workflows migrate values and explicit CRF, including zero', () => {
  const node = new Node();
  node.configure({ widgets_values: [false, 'audio/old', 'dots', 12, '#9750c4', 24, 0.2, 0.3,
    'h264', 0, 'opus', 160, 2, 8] });
  // Positional workflows predate bar_count and fades: keep their former fixed values.
  assert.deepEqual(values(node), { ...initial, enabled: false, filename_prefix: 'audio/old', bar_count: 64,
    fade_in: 1.5, fade_out: 2.5, style: 'dots', color: '#9750c4', dot_spacing: 24, glow: 0.2, trail: 0.3,
    video_codec: 'h264', h264_crf: 0, audio_codec: 'opus', opus_bitrate: 160, start: 2, duration: 8 });
  const copy = new Node();
  copy.configure(node.serialize());
  assert.deepEqual(values(copy), values(node));
});

test('workflows from before band_height reset gain, which meant a raw volume', () => {
  const node = new Node();
  const order = Object.keys(initial).filter(name => name !== 'band_height');
  node.configure({ properties: { sdcpp_audio_visualizer_widget_order: order },
    widgets_values: order.map(name => (name === 'gain' ? 12 : initial[name])) });
  assert.equal(widget(node, 'gain').value, 1.3);
  change(node, 'gain', 0.9);
  const copy = new Node();
  copy.configure(node.serialize());
  assert.equal(widget(copy, 'gain').value, 0.9);
  assert.equal(widget(copy, 'band_height').value, 0.35);
});

test('named widget orders survive reordering, renamed controls, and save/reload', () => {
  const node = new Node();
  node.configure({ properties: { sdcpp_audio_visualizer_widget_order: ['codec', 'dot', 'audio_bitrate', 'fps'] },
    widgets_values: ['h264', 32, 256, 30] });
  assert.equal(widget(node, 'video_codec').value, 'h264');
  assert.equal(widget(node, 'dot_spacing').value, 32);
  assert.equal(widget(node, 'opus_bitrate').value, 256);
  assert.equal(widget(node, 'fps').value, 30);
  const saved = node.serialize();
  assert.equal(saved.widgets_values.length, Object.keys(initial).length);
  assert.equal(saved.properties.sdcpp_audio_visualizer_widget_order.some(n => n.startsWith('__separator')), false);
  const copy = new Node();
  copy.configure(saved);
  assert.deepEqual(values(copy), values(node));
});

test('workflows saved before optimize_size turn it on; an explicit off survives save/reload', () => {
  const order = Object.keys(initial).filter(name => name !== 'optimize_size');
  const node = new Node();
  widget(node, 'optimize_size').value = false;
  node.configure({ properties: { sdcpp_audio_visualizer_widget_order: order },
    widgets_values: order.map(name => initial[name]) });
  assert.equal(widget(node, 'optimize_size').value, true);
  change(node, 'optimize_size', false);
  const saved = node.serialize();
  const names = saved.properties.sdcpp_audio_visualizer_widget_order;
  assert.equal(names.indexOf('optimize_size'), names.indexOf('bar_count') + 1);
  const copy = new Node();
  copy.configure(saved);
  assert.equal(widget(copy, 'optimize_size').value, false);
  assert.deepEqual(values(copy), values(node));
});

test('local workflows saved with fit_still keep the value as optimize_size', () => {
  const order = Object.keys(initial).map(name => name === 'optimize_size' ? 'fit_still' : name);
  const node = new Node();
  node.configure({ properties: { sdcpp_audio_visualizer_widget_order: order },
    widgets_values: order.map(name => name === 'fit_still' ? false : initial[name]) });
  assert.equal(widget(node, 'optimize_size').value, false);
});

test('separators follow current width and ignore a stale widget width', () => {
  const node = new Node();
  for (const width of [400, 700, 450]) {
    node.size[0] = width;
    for (const separator of node.widgets.filter(w => w.serialize === false)) {
      const points = [];
      separator.draw({ save() {}, restore() {}, beginPath() {}, stroke() {},
        moveTo(x, y) { points.push([x, y]); }, lineTo(x, y) { points.push([x, y]); } }, node, 500, 20);
      assert.deepEqual(points, [[12, 26], [width - 12, 26]]);
      assert.equal(separator.options.serialize, false);
    }
  }
});

test('workflows without vignette default to off; explicit strength survives save/reload', () => {
  const node = new Node();
  const order = Object.keys(initial).filter(name => name !== 'vignette');
  node.configure({ properties: { sdcpp_audio_visualizer_widget_order: order },
    widgets_values: order.map(name => initial[name]) });
  assert.equal(widget(node, 'vignette').value, 0);
  for (const strength of [0, 0.2, 0.4, 1]) {
    change(node, 'vignette', strength);
    const copy = new Node();
    copy.configure(node.serialize());
    assert.equal(widget(copy, 'vignette').value, strength);
    assert.equal(widget(copy, 'fps').value, 60);
  }
});

test('none hides spectrum controls and preserves settings across switching and reload', () => {
  const node = new Node();
  change(node, 'style', '(none)');
  change(node, 'fade_in', 0);
  change(node, 'fade_out', 3);
  for (const name of ['color', 'band_height', 'gain', 'glow', 'trail', 'dot_spacing']) {
    assert.equal(widget(node, name).hidden, true);
  }
  for (const name of ['vignette', 'fade_in', 'fade_out']) {
    assert.ok(!widget(node, name).hidden);
  }
  const copy = new Node();
  copy.configure(node.serialize());
  assert.deepEqual(values(copy), values(node));
  change(copy, 'style', 'bars');
  assert.ok(!widget(copy, 'color').hidden);
  assert.equal(widget(copy, 'gain').value, 1.3);
  assert.equal(widget(copy, 'fade_in').value, 0);
});

test('workflows without fade controls retain the original fade durations', () => {
  const node = new Node();
  const order = Object.keys(initial).filter(name => !name.startsWith('fade_'));
  node.configure({ properties: { sdcpp_audio_visualizer_widget_order: order },
    widgets_values: order.map(name => initial[name]) });
  assert.equal(widget(node, 'fade_in').value, 1.5);
  assert.equal(widget(node, 'fade_out').value, 2.5);
  assert.deepEqual(values(node), { ...initial, fade_in: 1.5, fade_out: 2.5 });
});

test('saved none style migrates to (none)', () => {
  const node = new Node();
  const order = Object.keys(initial);
  node.configure({ properties: { sdcpp_audio_visualizer_widget_order: order },
    widgets_values: order.map(name => name === 'style' ? 'none' : initial[name]) });
  assert.equal(widget(node, 'style').value, '(none)');
  assert.equal(widget(node, 'gain').hidden, true);
});

test('VP9 quality and WebM selection survive switching and save/reload', () => {
  const node = new Node();
  change(node, 'container', 'webm');
  change(node, 'video_codec', 'vp9');
  change(node, 'audio_codec', 'opus');
  change(node, 'vp9_crf', 40);
  assert.equal(widget(node, 'vp9_crf').hidden, undefined);
  assert.equal(widget(node, 'h265_crf').hidden, true);
  change(node, 'video_codec', 'h264');
  assert.equal(widget(node, 'vp9_crf').hidden, true);
  change(node, 'video_codec', 'vp9');
  const copy = new Node();
  copy.configure(node.serialize());
  assert.equal(widget(copy, 'container').value, 'webm');
  assert.equal(widget(copy, 'vp9_crf').value, 40);
  assert.equal(widget(copy, 'opus_bitrate').hidden, undefined);
  assert.deepEqual(values(copy), values(node));
});

test('pre-WebM named workflows keep codec settings and default to MP4', () => {
  const node = new Node();
  const order = Object.keys(initial).filter(n => !['container', 'vp9_crf'].includes(n));
  node.configure({ properties: { sdcpp_audio_visualizer_widget_order: order },
    widgets_values: order.map(n => n === 'h265_crf' ? 25 : initial[n]) });
  assert.equal(widget(node, 'container').value, 'mp4');
  assert.equal(widget(node, 'h265_crf').value, 25);
  assert.equal(widget(node, 'vp9_crf').value, 20);
});

 test('stereo controls migrate defaults and retain gap across style changes and reload', () => {
  const node = new Node();
  const order = Object.keys(initial).filter(n => !['stereo_mirror', 'stereo_gap'].includes(n));
  node.configure({ properties: { sdcpp_audio_visualizer_widget_order: order }, widgets_values: order.map(n => initial[n]) });
  assert.equal(widget(node, 'stereo_mirror').value, false);
  assert.equal(widget(node, 'stereo_gap').hidden, true);
  change(node, 'stereo_mirror', true);
  change(node, 'stereo_gap', 121);
  assert.ok(!widget(node, 'stereo_gap').hidden);
  change(node, 'style', '(none)');
  assert.equal(widget(node, 'stereo_gap').hidden, true);
  assert.equal(widget(node, 'stereo_mirror').hidden, true);
  change(node, 'style', 'spline');
  const copy = new Node();
  copy.configure(node.serialize());
  assert.deepEqual(values(copy), values(node));
  assert.ok(!widget(copy, 'stereo_gap').hidden);
});


test('spline thickness defaults on migration and survives switching and reload', () => {
  const node = new Node();
  const order = Object.keys(initial).filter(n => n !== 'line_thickness');
  node.configure({ properties: { sdcpp_audio_visualizer_widget_order: order }, widgets_values: order.map(n => initial[n]) });
  assert.equal(widget(node, 'line_thickness').value, 2);
  assert.equal(widget(node, 'line_thickness').hidden, true);
  change(node, 'style', 'spline');
  assert.ok(!widget(node, 'line_thickness').hidden);
  change(node, 'line_thickness', 8);
  for (const style of ['bars', 'dots', '(none)']) {
    change(node, 'style', style);
    assert.equal(widget(node, 'line_thickness').hidden, true);
  }
  change(node, 'style', 'spline');
  const copy = new Node();
  copy.configure(node.serialize());
  assert.equal(widget(copy, 'line_thickness').value, 8);
  assert.ok(!widget(copy, 'line_thickness').hidden);
});


test('new defaults preserve explicit gap and bitrate from existing workflows', () => {
  const node = new Node();
  assert.equal(widget(node, 'stereo_gap').value, 0);
  assert.equal(widget(node, 'opus_bitrate').value, 192);
  change(node, 'stereo_gap', 80);
  change(node, 'opus_bitrate', 128);
  const copy = new Node();
  copy.configure(node.serialize());
  assert.equal(widget(copy, 'stereo_gap').value, 80);
  assert.equal(widget(copy, 'opus_bitrate').value, 128);
});


test('bar count is bars-only and migrates and reloads without shifting values', () => {
  const node = new Node();
  const order = Object.keys(initial).filter(n => n !== 'bar_count');
  node.configure({ properties: { sdcpp_audio_visualizer_widget_order: order }, widgets_values: order.map(n => initial[n]) });
  assert.equal(widget(node, 'bar_count').value, 64);
  change(node, 'bar_count', 32);
  for (const style of ['dots', 'spline', '(none)']) {
    change(node, 'style', style);
    assert.equal(widget(node, 'bar_count').hidden, true);
  }
  change(node, 'style', 'bars');
  const copy = new Node();
  copy.configure(node.serialize());
  assert.equal(widget(copy, 'bar_count').value, 32);
  assert.ok(!widget(copy, 'bar_count').hidden);
  assert.equal(widget(copy, 'gain').value, 1.3);
});


test('new nodes default to MP4 H264 FLAC and preserve saved H265 or WebM choices', () => {
  const fresh = new Node();
  assert.equal(widget(fresh, 'container').value, 'mp4');
  assert.equal(widget(fresh, 'video_codec').value, 'h264');
  assert.equal(widget(fresh, 'audio_codec').value, 'flac');
  for (const [container, video, audio] of [['mp4', 'h265', 'flac'], ['webm', 'vp9', 'opus']]) {
    change(fresh, 'container', container);
    change(fresh, 'video_codec', video);
    change(fresh, 'audio_codec', audio);
    const copy = new Node();
    copy.configure(fresh.serialize());
    assert.equal(widget(copy, 'container').value, container);
    assert.equal(widget(copy, 'video_codec').value, video);
    assert.equal(widget(copy, 'audio_codec').value, audio);
  }
});
