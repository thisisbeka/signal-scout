"""Inspect a regularly sampled scalar sensor. No external FFT package required."""
import argparse
import cmath
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean, median


@dataclass
class Peak:
    frequency_hz: float
    amplitude: float


@dataclass
class Spike:
    index: int
    time_s: float
    value: float
    local_error: float


@dataclass
class Report:
    samples: int
    sample_rate_hz: float
    max_jitter_pct: float
    mean: float
    ac_rms: float
    peak_to_peak: float
    peak: Peak | None
    spikes: list[Spike]


def read_series(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != ["time_s", "value"]:
            raise ValueError("ожидалась шапка time_s,value")
        times, values = [], []
        for line, row in enumerate(rows, 2):
            if not row:
                continue
            if len(row) != 2 or len(times) >= 262144:
                raise ValueError(f"строка {line}: нужно 2 поля, до 262144 отсчётов")
            t, y = map(float, row)
            times.append(t)
            values.append(y)
        return times, values


def fft(values):
    """In-place radix-2 Cooley–Tukey on a copy, with bit-reversed input."""
    n = len(values)
    if n == 0 or n & (n - 1):
        raise ValueError("размер БПФ должен быть степенью двойки")
    out = list(values)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            out[i], out[j] = out[j], out[i]
    width = 2
    while width <= n:
        half = width // 2
        step = cmath.exp(-2j * math.pi / width)
        for start in range(0, n, width):
            w = 1
            for i in range(start, start + half):
                a, b = out[i], out[i + half] * w
                out[i], out[i + half] = a + b, a - b
                w *= step
        width *= 2
    return out


def spectrum(centered, rate):
    n = len(centered)
    size = 1 << (n - 1).bit_length()
    weighted = [v * (0.5 - 0.5 * math.cos(2 * math.pi * i / n))
                for i, v in enumerate(centered)]
    transformed = fft(weighted + [0.0] * (size - n))
    magnitudes = [4 * abs(x) / n for x in transformed[:size // 2 + 1]]
    magnitudes[0] = 0
    k = max(range(1, len(magnitudes)), key=magnitudes.__getitem__)
    if magnitudes[k] == 0:
        return None, magnitudes
    frequency = k * rate / size
    amplitude = magnitudes[k]
    if k == size // 2:
        amplitude /= 2
    elif k > 1:
        # Quadratic interpolation around the strongest FFT bin.
        left, mid, right = magnitudes[k-1:k+2]
        curvature = left - 2 * mid + right
        if curvature < 0:
            shift = (left - right) / (2 * curvature)
            frequency = (k + shift) * rate / size
            amplitude = mid - (left - right) * shift / 4
    magnitudes[-1] /= 2
    return Peak(frequency, amplitude), magnitudes


def spikes(times, values, threshold):
    residuals = [v - (values[i - 1] + values[i + 1]) / 2
                 for i, v in enumerate(values[1:-1], 1)]
    center = median(residuals)
    deviations = [abs(r - center) for r in residuals]
    scale = max(1.4826 * median(deviations), max(map(abs, values)) * 1e-12)
    # Keep only the strongest response around each sharp excursion.
    result = []
    padded = [0] + deviations + [0]
    for i, d in enumerate(deviations, 1):
        if d > threshold * scale and padded[i-1] < d >= padded[i+1]:
            result.append(Spike(i, times[i], values[i], residuals[i-1]))
    return result


def inspect(times, values, threshold=6):
    n = len(times)
    if n != len(values) or not 16 <= n <= 262144:
        raise ValueError("нужно от 16 до 262144 пар время–значение")
    if not 0 < threshold <= 1e6:
        raise ValueError("порог должен быть положительным и не выше 1000000")
    if any(not abs(v) <= 1e100 for v in values + times):
        raise ValueError("нужны конечные значения с модулем до 10¹⁰⁰")
    step = (times[-1] - times[0]) / (n - 1)
    if step < 1e-12:
        raise ValueError("ожидался возрастающий ряд времени с шагом от 10⁻¹² с")
    jitter = 100 * max(abs((b-a) / step - 1) for a, b in zip(times, times[1:]))
    if jitter > 1 + 1e-9:
        raise ValueError(f"отклонение шага {jitter:.3g}% выше 1%, нужна равномерная сетка")
    avg = values[0] if min(values) == max(values) else fmean(values)
    centered = [x - avg for x in values]
    peak, magnitudes = spectrum(centered, 1 / step)
    report = Report(n, 1 / step, jitter, avg, math.sqrt(fmean(x*x for x in centered)),
                    max(values) - min(values), peak, spikes(times, values, threshold))
    return report, magnitudes


def plot(report, values, magnitudes):
    """Preserve min and max per pixel column when rendering long traces."""
    def envelope(data, top, bottom, color):
        lo, hi = min(data), max(data)
        def y(v):
            return bottom - (bottom - top) * ((v - lo) / (hi - lo) if hi > lo else .5)
        commands = []
        n = len(data)
        chunk = math.ceil(n / 880)
        for start in range(0, n, chunk):
            block = data[start:start + chunk]
            extremes = {block.index(min(block)), block.index(max(block))}
            for j in sorted(extremes):
                x = 60 + 880 * (start + j) / (n - 1)
                commands.append(f"{x:.2f},{y(block[j]):.2f}")
        line = f'<polyline points="{" ".join(commands)}" fill="none" stroke="{color}" stroke-width="2"/>'
        if top == 110:
            for s in report.spikes[:200]:
                x = 60 + 880 * s.index / (n - 1)
                line += f'<circle cx="{x:.2f}" cy="{y(s.value):.2f}" r="5" fill="#ff8e74"/>'
        return line

    peak = f"{report.peak.frequency_hz:.3g} Hz" if report.peak else "—"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 540" width="1000" height="540">
<title>Signal Scout • {report.samples} samples • peak {peak}</title>
<rect width="1000" height="540" rx="20" fill="#101c2f"/>
<g font-family="monospace" font-size="17" fill="#c9d9ee">
<text x="60" y="55" font-size="25" fill="#64ebcf">SIGNAL SCOUT</text>
<text x="940" y="55" text-anchor="end">Fs {report.sample_rate_hz:.5g} Hz · {report.samples} samples</text>
<text x="60" y="90">TRACE  /  {min(values):.4g} … {max(values):.4g}</text>
<text x="940" y="90" text-anchor="end" fill="#ff8e74">{len(report.spikes)} spike(s)</text>
<path d="M60 110h880M60 190h880M60 270h880M60 350h880M60 420h880M60 490h880" stroke="#30435a"/>
{envelope(values, 110, 270, "#64ebcf")}
<text x="60" y="326">SPECTRUM  /  peak {peak}</text>
{envelope(magnitudes, 350, 490, "#99a8ff")}
<text x="60" y="518">0 Hz</text>
<text x="940" y="518" text-anchor="end">{report.sample_rate_hz/2:.5g} Hz</text>
</g></svg>"""


def main():
    parser = argparse.ArgumentParser(description="БПФ и поиск выбросов в CSV")
    parser.add_argument("input", type=Path)
    parser.add_argument("--threshold", type=float, default=6, help="порог в единицах MAD × 1.4826")
    parser.add_argument("--svg", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    try:
        paths = [p.resolve() for p in [args.input, args.svg, args.json] if p]
        if len(set(paths)) != len(paths):
            raise ValueError("выберите разные файлы")
        times, values = read_series(args.input)
        report, magnitudes = inspect(times, values, args.threshold)
        print(f"{report.samples} отсчётов · {report.sample_rate_hz:.6g} Гц · "
              f"отклонение шага {report.max_jitter_pct:.3g}%")
        print(f"Среднее {report.mean:.5g} · СКЗ без смещения {report.ac_rms:.5g} · "
              f"размах {report.peak_to_peak:.5g}")
        if report.peak:
            print(f"Пик {report.peak.frequency_hz:.5g} Гц · амплитуда ≈ {report.peak.amplitude:.5g}")
        else:
            print("Переменной составляющей нет")
        print(f"Подозрительные отсчёты: {len(report.spikes)}")
        for item in report.spikes[:10]:
            print(f"  #{item.index} · {item.time_s:.6g} с · значение {item.value:.6g}")
        if args.svg:
            args.svg.write_text(plot(report, values, magnitudes), encoding="utf-8")
        if args.json:
            args.json.write_text(json.dumps(asdict(report), indent=2, allow_nan=False) + "\n",
                                 encoding="utf-8")
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
