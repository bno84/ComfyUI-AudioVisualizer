"""Torch implementation of the visualizer's constant-Q analysis and rasterizer.

The former FFmpeg renderer defines the numerical conventions here.
Only reduced spectra and a bounded batch of image bands are kept on device.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import time

import numpy as np
import torch
import torch.nn.functional as F


MEASURE_H = 512
MARGIN = 6
BOTTOM_MARGIN = 3
SPECTRUM_CACHE_BYTES = 128 * 1024**2
WORKING_BYTES = 256 * 1024**2
OOM_ERRORS = (getattr(torch, "OutOfMemoryError", MemoryError),
              getattr(torch.cuda, "OutOfMemoryError", MemoryError), MemoryError)


def _is_oom(error):
    message = str(error).lower()
    return (isinstance(error, OOM_ERRORS) or "defaultcpuallocator: can't allocate memory" in message
            or "cuda out of memory" in message or "hip out of memory" in message)


def is_backend_error(error):
    message = str(error).lower()
    return (_is_oom(error) or isinstance(error, NotImplementedError)
            or message.startswith(("cuda error:", "hip error:", "cufft error:", "hipfft error:",
                                   "cublas error:", "hipblas error:", "rocblas error:"))
            or ("cuda" in message and ("not implemented for" in message or "could not run 'aten::" in message))
            or "no kernel image is available" in message or "cublas_status_not_supported" in message)


def _batch_size(bytes_per_frame, preferred):
    return max(1, min(preferred, WORKING_BYTES // max(1, bytes_per_frame)))


def _band_geometry(style, width, dot, bar_count):
    even_width = width - width % 2
    if style == "dots":
        columns = even_width // dot
        return 0, even_width, columns, columns * 11 // 32, 0
    columns = bar_count if style == "bars" else 64
    margin = MARGIN if even_width >= columns * (MARGIN + 1) else max(1, even_width // (columns * 3))
    x = margin if style == "bars" else 0
    inner = (even_width - x) & ~1
    return x, inner, columns, max(1, round(columns * 12 / 64)), margin


MAX_GAP = 6
CLEAN_SPACING = 6       # keeps bars at least 4 px wide, enough for 4:2:0 color
FIT_LIMIT = .1          # largest share of the still's width that fitting may remove
FIT_MIN_SPARE = 4       # smaller spare widths are not worth resampling the still
MIN_MIRRORED_HALF = 128  # narrowest stereo half the renderer accepts


def _bar_gap(spacing, mirrored):
    # About a quarter of the spacing, at most the original 6 px gap. Mirrored
    # spectra use even gaps so that the center gap matches the others.
    if spacing < 4:
        return 1
    if mirrored:
        return min(MAX_GAP, 2 * ((spacing + 4) // 8))
    return min(MAX_GAP, (spacing + 2) // 4) if spacing >= 6 else 1


def bar_layout(width, count, mirrored):
    """Lay out identical whole-pixel bars across one spectrum `width` pixels wide.

    Return (left, spacing, bar, spare): bar k covers `bar` pixels from
    left + k*spacing, and `spare` is the width left beyond the outer margins.
    Spacing below six pixels is even, so every bar has the same chroma
    alignment. Mirrored spectra end half a gap before their inner (right)
    edge. Outer margins match the band's bottom margin and shrink only when
    the bars need it. Below four pixels of spacing, already too thin to look
    even, gaps are one pixel and the mirrored center gap is two.
    Return None when the spectrum cannot hold two pixels per bar.
    """
    for edge in range(BOTTOM_MARGIN, -1, -1):
        avail = width - edge * (1 if mirrored else 2)
        for spacing in range((avail + MAX_GAP) // count, 1, -1):
            if spacing < 6 and spacing % 2:
                continue
            gap = _bar_gap(spacing, mirrored)
            used = count * spacing - gap + ((gap + 1) // 2 if mirrored else 0)
            if used <= avail:
                left = width - used if mirrored else (width - used) // 2
                return left, spacing, spacing - gap, avail - used
    return None


def fitted_size(width, height, count, mirrored, gap):
    """The size at most `width` wide whose bars fill the band exactly, or None.

    Only downscales, by at most FIT_LIMIT of the width, and keeps both sides
    even for yuv420p. Never fits below the widths the renderer accepts.
    """
    part = (width - gap) // 2 if mirrored else width
    layout = bar_layout(part, count, mirrored)
    if layout is None or layout[3] < FIT_MIN_SPARE:
        return None
    spare = layout[3]
    fitted = width - 2 * spare if mirrored else width - spare + (width - spare) % 2
    if fitted == width or fitted < width * (1 - FIT_LIMIT):
        return None
    fitted_part = (fitted - gap) // 2 if mirrored else fitted
    if (mirrored and fitted_part < MIN_MIRRORED_HALF) or fitted_part < 2 * count + 2:
        return None
    return fitted, max(2, 2 * int(height * fitted / width / 2 + .5))


def suggested_bar_count(width, height, mirrored, gap, optimize):
    """The most bars that keep CLEAN_SPACING and fill the band, for a still of this size.

    A band is filled when under FIT_MIN_SPARE pixels are left over, or when
    optimize_size may downscale the still to remove them. None when even
    eight bars are too thin for this width.
    """
    part = (width - gap) // 2 if mirrored else width
    clean = None
    for count in range(min(256, part // CLEAN_SPACING), 7, -1):
        layout = bar_layout(part, count, mirrored)
        if layout is None or layout[1] < CLEAN_SPACING:
            continue
        clean = clean or count
        if layout[3] < FIT_MIN_SPARE or (optimize and fitted_size(width, height, count, mirrored, gap)):
            return count
    return clean


def resize_still(pixels, width, height, fitted, fitted_height):
    """Downscale rgb24 bytes with antialiased bicubic filtering."""
    image = torch.frombuffer(bytearray(pixels), dtype=torch.uint8).view(height, width, 3)
    image = image.permute(2, 0, 1)[None].float()
    image = F.interpolate(image, size=(fitted_height, fitted), mode="bicubic", antialias=True, align_corners=False)
    return image[0].permute(1, 2, 0).round().clamp(0, 255).byte().contiguous().numpy().tobytes()


def _downmix(data, layout, mirrored):
    if mirrored:
        # Each half follows the CPU graph's mono-to-stereo rematrix.
        return data[:, [0, min(1, data.shape[1] - 1)]] * 2**-.5
    if data.shape[1] == 2 and layout.name == "stereo":
        return data
    weights = {
        "FL": (1, 0), "FR": (0, 1), "FC": (2**-.5, 2**-.5),
        "BL": (2**-.5, 0), "SL": (2**-.5, 0),
        "BR": (0, 2**-.5), "SR": (0, 2**-.5),
        "DL": (1, 0), "DR": (0, 1),
        "BC": (.5, .5), "LFE": (0, 0),
    }
    matrix = data.new_tensor([weights[channel.name] for channel in layout.channels])
    return (data.double() @ matrix.double()).float()


class Spectrum:
    """Sample a Nuttall-windowed constant-Q transform at video frame centers."""

    def __init__(self, width, columns, q, rate, fps, device):
        self.width, self.rate, self.fps = width, rate, fps
        self.device = device
        self.oversample = min(10, math.ceil(1920 / width))
        self.size = 1 << max(4, math.ceil(math.log2(rate * .17)))
        n = width * self.oversample
        frequency = 40 * (12000 / 40) ** ((np.arange(n) + .5) / n)
        time = np.clip(q / frequency, .001, .17)
        span = 8 * self.size / (time * rate)
        center = frequency * self.size / rate
        left = np.clip(np.ceil(center - span / 2), 0, self.size).astype(int)
        right = np.clip(np.floor(center + span / 2), 0, self.size - 1).astype(int)
        self.kernels = []
        # Neighbouring bands share most FFT bins. Multiply each group by
        # only the slice it needs, then recover both channels' powers.
        for first in range(0, n, 64):
            part = slice(first, first + 64)
            lo, hi = left[part].min(), right[part].max() + 1
            bins = np.arange(lo, hi)
            phase = 2 * np.pi * (bins - center[part, None]) / span[part, None]
            window = .355768 + .487396*np.cos(phase) + .144232*np.cos(2*phase) + .012604*np.cos(3*phase)
            window *= (1 - 2 * (bins % 2)) / self.size
            window *= ((bins >= left[part, None]) & (bins <= right[part, None])
                       & (frequency[part, None] <= rate / 2))
            kernel = torch.as_tensor(window.T.copy(), device=device, dtype=torch.float32)
            self.kernels.append((lo, hi, kernel.to(torch.complex64)))
        self.stencil = torch.arange(self.size, device=device) - self.size // 2
        self.horizontal = _area_weights(width, columns, 14, device)
        self.vertical = {}
        self.analysis_batch = _batch_size(self.size * 128 + n * 96, 64)

    def power_batches(self, audio, frames, mirrored, layout):
        return _batches(frames, self.analysis_batch, self.device,
                        lambda first, last: self._power(audio, first, last, mirrored, layout))

    def analyse(self, audio, frames, mirrored, layout, progress):
        shape = (2 if mirrored else 1, frames, self.width)
        if math.prod(shape) * 4 > SPECTRUM_CACHE_BYTES:
            return None
        try:
            cache = torch.empty(shape, device=self.device, dtype=torch.float32)
        except (RuntimeError, MemoryError) as error:
            if not _is_oom(error):
                raise
            return None
        for first, last, power in self.power_batches(audio, frames, mirrored, layout):
            cache[:, first:last].copy_(power.transpose(0, 1))
            if progress:
                progress(last, frames)
        return cache.unbind()

    def _power(self, audio, first, last, mirrored, layout):
        centers = torch.arange(first, last, device=self.device) * self.rate // self.fps
        begin = max(0, first * self.rate // self.fps - self.size // 2)
        end = min(len(audio), (last - 1) * self.rate // self.fps + self.size // 2)
        data = torch.as_tensor(audio[begin:end].copy(), device=self.device)
        data = _downmix(data, layout, mirrored).T
        idx = centers[:, None] + self.stencil
        valid = (idx >= 0) & (idx < len(audio))
        windows = data[:, (idx - begin).clamp(0, end - begin - 1)] * valid
        fft = torch.fft.fft(torch.complex(windows[0], windows[1]))
        # The real and imaginary inputs encode two real signals. The same
        # kernel on opposite FFT bins separates their complex amplitudes.
        flipped = fft.roll(-1, dims=-1).flip((-1,)).conj()
        # The negative counterpart for DC is the zero padding at bin N.
        flipped[..., 0] = 0
        # Complex GEMM keeps the real and imaginary components together and
        # is unaffected by torch's float32-only matmul precision setting.
        packed = torch.stack((fft + flipped, fft - flipped), dim=1)
        result = torch.cat([packed[..., lo:hi] @ kernel for lo, hi, kernel in self.kernels], dim=-1)
        power = torch.view_as_real(result).square().sum(-1)
        power = power.reshape(last-first, 2, self.width, self.oversample).mean(-1)
        return power if mirrored else power.mean(1, keepdim=True)

    def heights(self, power, level, height, rows):
        """Count thresholded rows without materializing a full spectrogram.

        Every source column increases monotonically towards the bottom.
        Area averaging preserves monotonicity, permitting a binary search
        for the first lit row of each destination column.
        """
        scaled = power * float(f"{level:.6g}") ** 2
        height_fraction = scaled.pow(1 / 3)
        brightness = (scaled * 512).clamp(max=1).pow(1 / 3)
        indices, weights, _ = self.horizontal
        height_fraction = height_fraction[:, indices]
        brightness = brightness[:, indices]
        low = torch.zeros_like(height_fraction[..., 0], dtype=torch.long)
        high = torch.full_like(low, rows)
        if (height, rows) not in self.vertical:
            self.vertical[height, rows] = _area_weights(height, rows, 12, self.device)
        vertical_indices, vertical_weights, taps = self.vertical[height, rows]
        for _ in range(rows.bit_length()):
            mid = (low + high) // 2
            row = mid.clamp(max=rows-1)
            source_rows = vertical_indices[row]
            threshold = (height - source_rows).float() * (1 / height)
            intensity = ((height_fraction.unsqueeze(-2) - threshold.unsqueeze(-1)).clamp(min=0)
                         / (height_fraction.unsqueeze(-2) + .0001))
            limited = (intensity * brightness.unsqueeze(-2) * 219).round()
            gray = (limited * (255 / 219)).round().to(torch.int32)
            # The area scaler retains seven fractional bits in its
            # horizontal intermediate and twelve bits in the vertical weights.
            reduced = (gray * weights.unsqueeze(-2)).sum(-1, dtype=torch.int32) >> 7
            vertical = reduced * vertical_weights[row]
            pixel = (vertical.sum(-1, dtype=torch.int32) + (1 << 18)) >> 19
            if taps > 1:
                # The x86 fast vertical filter rounds each contribution.
                # The last two rows take the scalar path to keep tail writes
                # inside the image allocation.
                fast = ((vertical >> 16).sum(-1, dtype=torch.int32) + (taps + 1)//2 + 3) >> 3
                pixel = torch.where(row < rows - 2, fast, pixel)
            lit = (pixel > 127) & (mid < rows)
            high = torch.where(lit, mid, high)
            low = torch.where(lit, low, torch.minimum(high, mid + 1))
        return rows - low

    def height_batch(self, height, rows):
        indices, _, _ = self.horizontal
        key = (height, rows)
        if key not in self.vertical:
            self.vertical[key] = _area_weights(height, rows, 12, self.device)
        vertical_indices, _, _ = self.vertical[key]
        return _batch_size(indices.numel() * vertical_indices.shape[-1] * 32, 64)

    def full_scale(self, power, height, *, batches=None):
        level = 4.0
        size = self.height_batch(height, height)
        for _ in range(8):
            if batches is None:
                def measure(first, last):
                    return self.heights(power[first:last], level, height, height).max()

                peak = max(value.item() for _, _, value in _batches(len(power), size, self.device, measure))
            else:
                peak = 0
                for batch in batches():
                    def measure(first, last):
                        return self.heights(batch[first:last], level, height, height).max()

                    for _, _, value in _batches(len(batch), size, self.device, measure):
                        peak = max(peak, value.item())
            peak /= height
            if peak >= 1:
                level /= 8
            elif peak < .2:
                level *= 64 if peak == 0 else (.6 / peak) ** 1.5
            else:
                return level * peak ** -1.5
        return 1.0


def _area_weights(source, target, bits, device):
    step = source / target
    increment = ((source << 16) + target // 2) // target
    centers = (np.arange(target) + .5) * increment / 65536 - .5
    if step < 1:
        index = np.floor(centers).astype(int)[:, None] + np.arange(2)
        weights = 1 - abs(centers[:, None] - index)
    else:
        start = centers - step / 2
        end = centers + step / 2
        index = np.floor(start + .5).astype(int)[:, None] + np.arange(math.ceil(step) + 2)
        weights = (np.minimum(end[:, None], index + .5) - np.maximum(start[:, None], index - .5)).clip(0)
        weights /= weights.sum(axis=1, keepdims=True)
    # Carry quantization error between neighbouring taps so each row
    # remains normalized in the scaler's integer representation.
    cumulative = np.floor(weights.cumsum(axis=1) * (1 << bits) + .5)
    weights = np.diff(cumulative, axis=1, prepend=0).astype(np.int32)
    taps = int((weights != 0).sum(axis=1).max())
    return (torch.as_tensor(index.clip(0, source - 1), device=device),
            torch.as_tensor(weights, device=device), taps)


def _batches(count, size, device, fn):
    first = 0
    while first < count:
        last = min(first + size, count)
        try:
            result = fn(first, last)
        except (RuntimeError, MemoryError) as error:
            if size == 1 or not _is_oom(error):
                raise
        else:
            yield first, last, result
            del result
            first = last
            continue
        size //= 2
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _spline(values, width, height, thickness):
    thickness = min(thickness, height - 2, width - 2)
    radius = thickness / 2 + .5
    values = values.double()
    delta = values.diff(dim=-1)
    left, right = delta[:, :-1], delta[:, 1:]
    slopes = torch.cat((delta[:, :1],
                        torch.where(left * right > 0, 2 * left * right / (left + right), 0),
                        delta[:, -1:]), dim=1)
    x = torch.linspace(radius, width - 1 - radius, width * 2, dtype=values.dtype, device=values.device)
    position = torch.linspace(0, 63, len(x), dtype=values.dtype, device=values.device)
    band = position.long().clamp(max=62)
    t = position - band
    t2, t3 = t.square(), t.pow(3)
    y = ((2*t3 - 3*t2 + 1) * values[:, band] + (t3 - 2*t2 + t) * slopes[:, band]
         + (-2*t3 + 3*t2) * values[:, band + 1] + (t3 - t2) * slopes[:, band + 1])
    y = height - 1 - radius - (y / height).clamp(0, 1) * (height - 1 - 2 * radius)
    x0, y0 = x[:-1], y[:, :-1]
    dx, dy = x.diff(), y.diff()
    # Each segment writes only to the pixels in its bounding rectangle.
    # A maximum reduction unions the round caps and overlapping segments.
    reach = math.ceil(radius)
    px = x0.floor().long()[:, None] + torch.arange(-reach, reach + 2, device=x.device)
    # The segment's vertical travel accounts for steep portions of the line.
    span = math.ceil(dy.abs().max().item())
    columns = 2 * reach + 2
    segments = _batch_size(len(values) * columns * (columns + span) * 64, len(x0))
    result = torch.zeros((len(values), height*width), dtype=torch.float32, device=x.device)
    for first in range(0, len(x0), segments):
        part = slice(first, first + segments)
        _spline_segments(result, x0[part], y0[:, part], y[:, 1:][:, part],
                         dx[part], dy[:, part], px[part], width, height, reach, span, radius)
    return (result.reshape(-1, height, width) * 255).byte()


def _spline_segments(result, x0, y0, y1, dx, dy, px, width, height, reach, span, radius):
    py = torch.minimum(y0, y1).floor().long()[..., None] + torch.arange(
        -reach, reach + span + 2, device=x0.device)
    xx = px[None, :, None, :] - x0[None, :, None, None]
    yy = py[..., None] - y0[..., None, None]
    dx, dy = dx[None, :, None, None], dy[..., None, None]
    fraction = ((xx*dx + yy*dy) / (dx.square() + dy.square())).clamp(0, 1).nan_to_num()
    coverage = (radius - torch.hypot(xx - fraction*dx, yy - fraction*dy)).clamp(0, 1)
    valid = ((px >= 0) & (px < width))[None, :, None, :] & ((py >= 0) & (py < height))[..., None]
    index = py.clamp(0, height-1)[..., None] * width + px.clamp(0, width-1)[None, :, None, :]
    result.scatter_reduce_(1, index.flatten(1), (coverage.float()*valid).flatten(1), reduce="amax")


def _nearest(source, target, device):
    # swscale increments a 16-bit fixed-point position from the pixel center.
    step = ((source << 16) + target // 2) // target
    return ((torch.arange(target, device=device) * step + (step // 2)) >> 16).clamp(max=source - 1)


class Band:
    """Rasterize a reduced spectrum into the selected mask geometry."""

    def __init__(self, style, width, height, x, inner, columns, dot, thickness, margin, device, mirrored=False):
        self.style, self.width, self.height = style, width, height
        self.x, self.inner, self.thickness = x, inner, thickness
        self.rows = height // dot if style == "dots" else height
        if style == "spline":
            return
        self.y_index = _nearest(self.rows, height, device)
        if style == "bars":
            # Identical bars across the whole spectrum width; see bar_layout.
            left, spacing, bar, _ = bar_layout(inner, columns, mirrored)
            px = torch.arange(inner, device=device) - left
            column = px.div(spacing, rounding_mode="floor")
            self.x_index = column.clamp(0, columns - 1)
            self.grid = ((px >= 0) & (px.remainder(spacing) < bar) & (column < columns)).byte() * 255
            return
        self.x_index = _nearest(max(1, columns), inner, device)
        dtype = torch.float64
        px = torch.arange(inner, device=device, dtype=dtype)
        if not columns:
            # The CPU grid is empty when a dot is wider than the image.
            self.grid = torch.zeros((height, inner), device=device, dtype=torch.uint8)
        elif style == "dots":
            py = torch.arange(height, device=device, dtype=dtype)
            dx = (((px + .5) * columns / inner).remainder(1) - .5) * inner / columns
            dy = (((py + .5) * self.rows / height).remainder(1) - .5) * height / self.rows
            self.grid = ((dot * .4 - torch.hypot(dx, dy[:, None])).clamp(0, 1) * 255).byte()

    def mask(self, heights):
        if self.style == "spline":
            mask = _spline(heights, self.inner, self.height, self.thickness)
        else:
            mask = ((self.rows - self.y_index[:, None]) <= heights[:, None, self.x_index])
            mask = mask * self.grid
        return F.pad(mask, (self.x, self.width - self.inner - self.x))


def _vignette(image, strength):
    height, width = image.shape[:2]
    dtype = torch.float64
    y = (torch.arange(height, device=image.device, dtype=dtype) - height / 2).trunc()
    x = (torch.arange(width, device=image.device, dtype=dtype) - width / 2).trunc()
    angle = np.float32(math.pi / 2 * float(f"{strength:.12g}"))
    factor = ((angle / math.hypot(height / 2, width / 2)) * torch.hypot(x, y[:, None])).cos().pow(4).float()
    # The filter dithers once, before the still is looped. Generate the LCG
    # states in parallel by exponentiating its affine update modulo 2**32.
    flat = image.view(-1, 3)
    output = torch.empty_like(flat)
    tile = WORKING_BYTES // (3 * 48)
    for first in range(0, len(flat), tile):
        last = min(first + tile, len(flat))
        jumps = torch.arange(first * 3, last * 3, device=image.device)
        states = torch.zeros_like(jumps)
        multiplier, increment = 1664525, 1013904223
        for bit in range((last * 3).bit_length()):
            states = torch.where((jumps >> bit) & 1 != 0, (states*multiplier + increment) & 0xffffffff, states)
            increment = (increment * (multiplier + 1)) & 0xffffffff
            multiplier = (multiplier * multiplier) & 0xffffffff
        output[first:last] = (flat[first:last] * factor.view(-1)[first:last, None].to(dtype)
                              + states.to(dtype).view(-1, 3) / 2**32).byte()
    return output.view_as(image)


def _blur(mask):
    # A forward and a backward first-order recurrence give a symmetric
    # geometric impulse response. The endpoints extend as constant values.
    lam = 5**2 / 2
    pole = (1 + 2*lam - math.sqrt(1 + 4*lam)) / (2*lam)
    radius = 56
    taps = torch.arange(-radius, radius + 1, device=mask.device).abs()
    kernel = (1 - pole) / (1 + pole) * pole**taps

    def axis(values):
        size = values.shape[-1]
        fft_size = 1 << (size + 2*radius - 1).bit_length()
        signal = F.pad(values, (radius, fft_size - size - radius, 0, 0), mode="replicate")
        response = F.pad(kernel, (0, fft_size - kernel.numel())).roll(-radius)
        filtered = torch.fft.irfft(torch.fft.rfft(signal) * torch.fft.rfft(response), n=fft_size)
        convolved = filtered[..., radius:radius+size]
        # The backward recurrence extends the final *forward-filtered*
        # sample. Correct the finite convolution's right boundary for it.
        tail = pole**torch.arange(values.shape[-1], 0, -1, device=values.device)
        return convolved + (convolved[..., -1:] - values[..., -1:]) * tail

    horizontal = axis(mask[:, None].float())
    return axis(horizontal.transpose(-1, -2)).transpose(-1, -2)[:, 0].round().clamp(0, 255).byte()


def _hex_color(color):
    return color.removeprefix("#").removeprefix("0x")


def _color_alpha(color):
    digits = _hex_color(color)
    return int(digits[6:], 16) if len(digits) == 8 else 255


def _rgb_color(color, device):
    digits = _hex_color(color)
    return torch.tensor([int(digits[i:i+2], 16) for i in (0, 2, 4)], device=device, dtype=torch.int32)


def _overlay(rgb, color, mask, opacity):
    alpha = (mask.float() * opacity).round().to(torch.int32)[..., None]
    rgb = rgb.int()
    mixed = torch.addcmul(rgb * 255 + 128, color - rgb, alpha)
    return mixed.mul_(257).bitwise_right_shift_(16).byte()


def _yuv(rgb):
    r, g, b = rgb.to(torch.int32).unbind(-1)
    y = r.mul(8414).add_(g, alpha=16519).add_(b, alpha=3208)
    y = y.add_((16 << 15) + (1 << 14)).bitwise_right_shift_(15).byte()
    # RGB chroma is centered in each 2x2 block. The horizontal pair
    # is averaged on input, and the two rows are then downsampled.
    def subsample(channel):
        pair = channel[..., ::2] + channel[..., 1::2]
        return pair[..., ::2, :] + pair[..., 1::2, :]

    r, g, b = [subsample(channel) for channel in (r, g, b)]
    offset = (128 << 17) + (1 << 16)
    u = r.mul(-4857).add_(g, alpha=-9535).add_(b, alpha=14392)
    v = r.mul(14392).add_(g, alpha=-12052).add_(b, alpha=-2339)
    u = u.add_(offset).bitwise_right_shift_(17).byte()
    v = v.add_(offset).bitwise_right_shift_(17).byte()
    return y, u, v


def _fade_factors(frames, fps, duration, fade_in, fade_out):
    def ticks(seconds):
        micros = int(float(f"{seconds:.12g}") * 1_000_000)
        return (micros * fps + 500000) // 1000000

    factors = np.full((frames, 2), 65535, dtype=np.int32)
    n = np.arange(frames)
    if fade_in:
        count = ticks(fade_in)
        factors[:, 0] = np.minimum(65535, n * 65535 // count) if count else np.minimum(65535, n * 2621)
    if fade_out:
        offset = ticks(max(0, duration - fade_out))
        count = ticks(fade_out)
        elapsed = np.maximum(0, n - offset)
        factors[:, 1] -= (np.minimum(65535, elapsed * 65535 // count) if count
                          else np.minimum(65535, elapsed * 2621))
    return factors


class Composition:
    """Composite batched masks over a cached still and emit packed planes."""

    def __init__(self, pixels, width, height, band_height, bottom, x, inner, color, glow, trail,
                 vignette, fades, device):
        self.device, self.fades = device, fades
        self.x, self.right = x, x + inner
        self.glow, self.trail, self.previous = glow, trail, None
        self.first = height - band_height - bottom
        self.last = self.first + band_height
        self.scene = torch.as_tensor(np.frombuffer(pixels, np.uint8).copy(), device=device).reshape(height, width, 3)
        if vignette:
            self.scene = _vignette(self.scene, vignette)
        self.still = _yuv(self.scene)
        if band_height:
            self.region = self.scene[self.first:self.last, self.x:self.right].int()
            self.color = _rgb_color(color, device)

    def planes(self, masks, first, last, repeated_after=None):
        previous = self.previous
        if self.trail:
            filtered = []
            for i, mask in enumerate(masks):
                if previous is None or repeated_after is None or first + i < repeated_after:
                    previous = mask.float() if previous is None else torch.maximum(mask, previous * self.trail)
                filtered.append((previous + .5).byte())
            masks = torch.stack(filtered)
        region = self.region if self.last > self.first else None
        if self.glow:
            region = _overlay(region, self.color, _blur(masks), self.glow)
        if self.last > self.first:
            region = _overlay(region, self.color, masks, .9)
        if self.last > self.first and region.shape[-2] != self.scene.shape[1]:
            original = self.scene[self.first:self.last]
            region = torch.cat((original[:, :self.x].expand(len(region), -1, -1, -1), region,
                                original[:, self.right:].expand(len(region), -1, -1, -1)), dim=2)
        fade = self.fades[first:last]
        if np.any(fade < 65535):
            scene = self.scene.expand(last - first, -1, -1, -1).clone()
            if self.last > self.first:
                scene[:, self.first:self.last] = region
            for factors in fade.T:
                if np.any(factors < 65535):
                    factor = torch.as_tensor(factors.copy(), device=self.device)[:, None, None, None]
                    scene = ((scene * factor + 32768) >> 16).byte()
            result = _yuv(scene)
        elif self.last > self.first:
            start, end = self.first & ~1, (self.last + 1) & ~1
            top = self.scene[start:self.first].expand(last - first, -1, -1, -1)
            bottom = self.scene[self.last:end].expand(last - first, -1, -1, -1)
            cropped = _yuv(torch.cat((top, region, bottom), dim=1))
            result = tuple(plane.expand(last - first, -1, -1).clone() for plane in self.still)
            for i, (plane, band) in enumerate(zip(result, cropped)):
                shift = int(i != 0)
                plane[:, start >> shift:end >> shift] = band
        else:
            result = tuple(plane.expand(last - first, -1, -1) for plane in self.still)
        return result, previous

    def batches(self, masks, frames, repeated_after=None, size=8, timings=None):
        def compose(first, last):
            began = time.perf_counter()
            planes, previous = self.planes(masks(first, last), first, last, repeated_after)
            planes = [plane.cpu().numpy() for plane in planes]
            self.previous = previous
            if timings is not None:
                timings["composition"] = timings.get("composition", 0.0) + time.perf_counter() - began
            return planes

        batches = _batches(frames, size, self.device, compose)
        if self.device.type != "cuda":
            for _, _, planes in batches:
                yield from zip(*planes)
            return

        # Overlap the next batch's GPU work with PyAV encoding on the caller.
        # Keep only one batch queued and join the worker on cancellation.
        stream = torch.cuda.current_stream(self.device)

        def next_batch():
            with torch.cuda.stream(stream):
                return next(batches, None)

        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(next_batch)
            try:
                while (batch := pending.result()) is not None:
                    _, last, planes = batch
                    if last < frames:
                        pending = executor.submit(next_batch)
                    yield from zip(*planes)
                    if last == frames:
                        break
            finally:
                pending.cancel()


def render_frames(pixels, width, height, audio, rate, layout, style, band_h, dot, fps, gain, color,
                  glow, trail, vignette, fade_in, fade_out, stereo, gap, thickness, bar_count,
                  device, frames, progress, *, on_mask=None, timings=None):
    device = torch.device(device)
    duration = len(audio) / rate
    fades = _fade_factors(frames, fps, duration, fade_in, fade_out)
    repeated_after = None
    x, inner = 0, width
    if style == "(none)":
        glow = trail = 0

        def masks(first, last):
            return None
    else:
        part_width = (width - gap) // 2 if stereo else width
        x, inner, columns, q, margin = _band_geometry(style, part_width, dot, bar_count)
        spectrum = Spectrum(inner, max(1, columns), q, rate, fps, device)
        # The reference emits an EOF spectrum at or after the end of the clip.
        # Normalization sees that spectrum, while framesync holds the last
        # on-time mask until the video ends.
        lookahead = spectrum.size // 2
        regular = min(frames, max(0, ((len(audio) - lookahead + 1) * fps + rate - 1) // rate))
        analysed = min(frames, regular + 1)
        power = spectrum.analyse(audio, analysed, stereo, layout, progress)

        def measure(channel):
            def batches():
                for _, last, values in spectrum.power_batches(audio, analysed, stereo, layout):
                    if progress:
                        progress(last, frames)
                    yield values[:, channel]
            return spectrum.full_scale(None, MEASURE_H, batches=batches)

        level = (min(spectrum.full_scale(part, MEASURE_H) for part in power) if power is not None
                 else min(measure(channel) for channel in range(2 if stereo else 1))) * gain ** 1.5
        if progress:
            progress(frames, frames)
        repeated_after = regular
        if style == "bars":
            # The analysis keeps the original geometry; only the bar raster
            # spans the whole spectrum width.
            band = Band(style, part_width, band_h, 0, part_width, columns, dot, thickness, margin, device,
                        mirrored=stereo)
        else:
            band = Band(style, part_width if stereo else (width if style == "spline" else inner),
                        band_h, x if stereo else 0, inner, columns, dot, thickness, margin, device)

        def masks(first, last):
            if not regular:
                # Before the first timestamped mask, alphamerge leaves the
                # solid layer's own alpha in place.
                return torch.full((last-first, band_h, inner if not stereo else width),
                                  _color_alpha(color), dtype=torch.uint8, device=device)
            start, end = min(first, regular - 1), min(last, regular)
            current = (spectrum._power(audio, start, end, stereo, layout).unbind(1) if power is None
                       else tuple(part[start:end] for part in power))
            parts = []
            for part in current:
                height_batch = spectrum.height_batch(band_h, band.rows)
                if len(part) <= height_batch:
                    heights = spectrum.heights(part, level, band_h, band.rows)
                else:
                    heights = torch.cat([spectrum.heights(chunk, level, band_h, band.rows)
                                         for chunk in part.split(height_batch)])
                if last > end:
                    heights = torch.cat((heights, heights[-1:].expand(last - first - len(heights), -1)))
                parts.append(band.mask(heights))
            if stereo:
                result = torch.cat((parts[0], parts[0].new_zeros((last-first, band_h, width-2*part_width)),
                                    parts[1].flip((-1,))), dim=-1)
            else:
                result = parts[0]
            if on_mask:
                on_mask(first, result)
            return result

        if stereo or style in ("spline", "bars"):
            x, inner = 0, width
    composition = Composition(pixels, width, height, band_h, BOTTOM_MARGIN, x, inner,
                                color, glow, trail, vignette, fades, device)
    working = width * height * 2 + width * band_h * 44
    if fade_in or fade_out:
        working = max(working, width * height * 36)
    if glow:
        padded_width = 1 << (width + 111).bit_length()
        padded_height = 1 << (band_h + 111).bit_length()
        working = max(working, 24 * max(band_h * padded_width, width * padded_height))
    if style == "spline":
        # The segment work is tiled inside _spline. Account for its fixed
        # workspace separately by reducing the number of concurrent masks.
        reach = 2 * math.ceil(thickness / 2 + .5) + 2
        working = max(working, 2 * inner * reach**2 * 64)
    return composition.batches(masks, frames, repeated_after, _batch_size(working, 8), timings)
