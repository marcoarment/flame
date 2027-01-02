"""Regenerate the self-contained page, SVGs and tables of PREVIOUS-ENCODER.md from the checked-in CSVs."""

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RATES = (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
CODECS = {
    "flame": "FLAME",
    "stock": "Stock LAME",
    "compressor": "Apple MP3",
    "opus": "Opus",
    "heaac": "HE-AAC",
}
GROUPS = {
    "all": "Balanced",
    "speech": "Speech",
    "music": "Music",
    "mixed": "Speech + music",
    "library": "WAV / FLAC library",
    "stereo_width": "Stereo width",
    "feeds": "Top 500 transcodes",
}
FULL = ("all", "speech", "music", "mixed")
CROSS = ("visqol", "cdpam", "lsd", "mag_nmr")
MP3_CODECS = ("flame", "stock", "compressor")
SPEED_CODECS = (*MP3_CODECS, "opus")
MP3 = ("haaqi", "pesq", "wf_nmr")
LOWER = ("cdpam", "lsd", "mag_nmr", "wf_nmr", "lsd_hi", "lsd_mid", "hole_8_16")
METRICS = {
    "eq": ("Equivalent stock LAME bitrate", "kbps", 0),
    "visqol": ("ViSQOL Audio", "MOS-LQO", 3),
    "cdpam": ("CDPAM distance", "× 1,000", 2),
    "lsd": ("Spectral envelope error", "dB", 2),
    "mag_nmr": ("Magnitude Bark NMR", "dB", 2),
    "haaqi": ("HAAQI", "index", 3),
    "pesq": ("PESQ wideband", "MOS-LQO", 3),
    "wf_nmr": ("Waveform Bark NMR", "dB", 2),
    "lsd_mid": ("Midrange error", "1–5 kHz · dB", 2),
    "lsd_hi": ("Treble error", "5–20 kHz · dB", 2),
    "hole_8_16": ("Treble dropouts", "8–16 kHz · %", 2),
    "file_kbps": ("File bitrate", "kbps", 1),
}


def monotone(values):
    """Equal-weight isotonic regression for the reference curve."""
    blocks = []
    for value in values:
        blocks.append((value, 1))
        while len(blocks) > 1 and blocks[-1][0] < blocks[-2][0]:
            y, n = blocks.pop()
            x, m = blocks.pop()
            blocks.append(((m * x + n * y) / (m + n), m + n))
    return [value for value, n in blocks for _ in range(n)]


def match(curve, target):
    if target < curve[0]:
        return RATES[0], -1
    if target > curve[-1]:
        return RATES[-1], 1
    for i, y in enumerate(curve):
        if y == target:
            return RATES[i], 0
        if y > target:
            t = (target - curve[i - 1]) / (y - curve[i - 1])
            return RATES[i - 1] * (RATES[i] / RATES[i - 1]) ** t, 0
    raise ValueError(target)


def equivalents(series):
    # Each metric is inverted separately. Bound out-of-range values before taking the median.
    sign = {k: (-1 if k in LOWER else 1) for k in CROSS}
    curves = {
        k: monotone([sign[k] * series["stock"][b][k] for b in RATES]) for k in CROSS
    }
    for codec, points in series.items():
        for b, row in points.items():
            if codec == "stock":
                row.update(eq=b, bound=0)
                continue
            estimates = sorted(match(curves[k], sign[k] * row[k]) for k in CROSS)
            row["eq"] = statistics.mean([estimates[1][0], estimates[2][0]])
            row["bound"] = estimates[1][1] + estimates[2][1]
            row["bound"] = max(-1, min(1, row["bound"]))


def aggregate():
    samples = {
        m["clip"]: m["category"] for m in csv.DictReader((HERE / "samples.csv").open())
    }
    counts = Counter(samples.values())
    assert set(counts) == set(GROUPS) - {"all"}
    assert counts["speech"] == counts["music"] == counts["mixed"] == 8
    counts["all"] = 24
    buckets = defaultdict(list)
    seen = set()
    for r in csv.DictReader((HERE / "scores.csv").open()):
        g, b, c = r["category"], int(r["br"]), r["codec"]
        key = (r["clip"], b, c)
        assert samples[key[0]] == g and key not in seen and c in CODECS, key
        assert b in (RATES if g in FULL else (64, 80)) and (c != "heaac" or b <= 80)
        seen.add(key)
        for k in CROSS + ("file_kbps",):
            assert math.isfinite(float(r[k]))
        for k in MP3:
            assert bool(r[k]) == (c in MP3_CODECS)
        buckets[g, b, c].append(r)
        if g in FULL:
            buckets["all", b, c].append(r)
    groups, paired = {}, {}
    for g in GROUPS:
        paired[g] = {}
        series = {c: {} for c in CODECS}
        for b in RATES if g in FULL else (64, 80):
            stock = {r["clip"]: r for r in buckets[g, b, "stock"]}
            paired[g][b] = {}
            for c in CODECS:
                if c == "heaac" and b > 80:
                    continue
                bucket = buckets[g, b, c]
                assert len(bucket) == counts[g], (g, b, c, len(bucket))
                if c != "stock":
                    paired[g][b][c] = {}
                    for metric in CROSS:
                        sign = -1 if metric in LOWER else 1
                        diff = [
                            sign * (float(r[metric]) - float(stock[r["clip"]][metric]))
                            for r in bucket
                        ]
                        paired[g][b][c][metric] = [
                            sum(x > 0 for x in diff),
                            sum(x == 0 for x in diff),
                            sum(x < 0 for x in diff),
                        ]
                row = {}
                for k in METRICS:
                    if k == "eq":
                        continue
                    a = [float(r[k]) for r in bucket if r[k] != ""]
                    if a:
                        assert all(map(math.isfinite, a))
                        row[k] = statistics.mean(a)
                series[c][b] = row
        if g in FULL:
            equivalents(series)
        groups[g] = series
    return dict(
        groups=groups,
        paired=paired,
        counts=counts,
        labels=GROUPS,
        codecs=CODECS,
        mp3=MP3_CODECS,
        speed=speed(),
        rates=RATES,
        metrics=METRICS,
        lower=LOWER,
        clips=len(samples),
        encodes=len(seen),
    )


def replace(text, start, end, body):
    before, after = text.split(start)
    _, after = after.split(end)
    return before + start + "\n" + body + "\n" + end + after


def publish(data):
    page = ROOT / "FLAME-COMPARISON.html"
    body = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    page.write_text(
        replace(
            page.read_text(),
            '<script type="application/json" id="data">',
            "</script><!-- data -->",
            body,
        )
    )
    with (HERE / "means.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["category", "clips", "codec", "kbps", "bound", *METRICS])
        for g, series in data["groups"].items():
            for codec, points in series.items():
                for b, row in points.items():
                    writer.writerow(
                        [
                            g,
                            data["counts"][g],
                            codec,
                            b,
                            {-1: "≤", 1: "≥"}.get(row.get("bound"), ""),
                            *[round(row[k], 6) if k in row else "" for k in METRICS],
                        ]
                    )
    for dark in (False, True):
        for name, keys in [
            ("equivalent-bitrate", ["eq"]),
            ("quality-metrics", CROSS),
            ("mp3-metrics", MP3),
        ]:
            out = HERE.parent / (name + ("-dark" if dark else "-light") + ".svg")
            out.write_text(svg(data["groups"]["all"], keys, dark))
        out = HERE.parent / ("encoding-speed" + ("-dark" if dark else "-light") + ".svg")
        out.write_text(speed_svg(data["speed"], dark))
    readme = ROOT / "PREVIOUS-ENCODER.md"
    text = readme.read_text()
    rows = ["| " + " | ".join(row) + " |" for row in data["speed"]]
    rows.insert(1, "|:---|" + "---:|" * len(SPEED_CODECS))
    for name, body in [("results", tables(data)), ("speed", "\n".join(rows))]:
        text = replace(
            text, "<!-- " + name + " -->", "<!-- /" + name + " -->", "\n" + body + "\n"
        )
    readme.write_text(text)


def svg(series, keys, dark):
    bg, fg, muted, line = (
        ("#0d1117", "#f0f4f8", "#aebac9", "#303946")
        if dark
        else ("#ffffff", "#182331", "#536273", "#dde3ea")
    )
    colors = dict(
        zip(
            CODECS,
            ("#ff9500", "#aebacd", "#42d5b3", "#50b3ff", "#d2a3ff")
            if dark
            else ("#dc7000", "#58677b", "#007968", "#1169c6", "#893fc0"),
        )
    )
    styles = dict(zip(CODECS, ("", "4 4", "", "", "2 4")))
    mp = keys == MP3
    eq = keys == ["eq"]
    cols = 1 if eq else 2
    codes = MP3_CODECS if mp else list(CODECS)
    height = 368 if eq else 548
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="880" height="{height}" viewBox="0 0 880 {height}" role="img">',
        "<title>" + escape(" • ".join(METRICS[k][0] for k in keys)) + "</title>",
        "<style>text{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;font-variant-numeric:tabular-nums}</style>",
        f'<rect width="880" height="{height}" fill="{bg}" rx="10"/>',
    ]

    def label(x, y, text, size=12, color=muted, weight=400, anchor="start"):
        parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>'
        )

    def path(c, pts):
        width = 3.4 if c == "flame" else 2.25
        dash = f' stroke-dasharray="{styles[c]}"' if styles[c] else ""
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        parts.append(
            f'<polyline fill="none" stroke="{colors[c]}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{dash} points="{coords}"/>'
        )

    for i, c in enumerate(codes):
        x = 24 + 160 * i
        path(c, [(x, 24), (x + 24, 24)])
        label(x + 32, 29, CODECS[c], 14, fg, 600)
    for j, k in enumerate(keys):
        left = 22 + (j % cols) * 432
        top = 60 + (j // cols) * 232
        width = 836 if eq or (mp and j == 2) else 402
        x0, x1 = left + 42, left + width - 16
        y0, y1 = top + 25, top + (248 if eq else 190)
        title, unit, _ = METRICS[k]
        label(left, top, title, 16, fg, 600)
        label(
            left + width - 4,
            top,
            unit + (" ↓" if k in LOWER else " ↑"),
            13,
            muted,
            500,
            "end",
        )
        values = [point[k] for c in codes for point in series[c].values()]
        if eq:
            ticks = [32, 48, 64, 80, 112, 160, 224, 320]
            y = lambda v: y1 - (y1 - y0) * math.log10(v / 32)
        else:
            span = max(values) - min(values)
            step = next(
                n * 10**e
                for e in range(-6, 5)
                for n in (1, 2, 2.5, 5)
                if n * 10**e >= span / 5
            )
            lo = math.floor(min(values) / step)
            hi = math.ceil(max(values) / step)
            ticks = [i * step for i in range(lo, hi + 1)]

            def y(v):
                t = (v / step - lo) / (hi - lo)
                return y0 + (y1 - y0) * (t if k in LOWER else 1 - t)

        def x(v):
            return x0 + (x1 - x0) * math.log10(v / 32)

        for v in ticks:
            parts.append(f'<path stroke="{line}" d="M{x0} {y(v):.2f}H{x1}"/>')
            label(x0 - 8, y(v) + 4, f"{v:g}".replace("-", "−"), anchor="end")
        for b in RATES if width > 600 else (32, 48, 64, 96, 128, 192, 320):
            label(x(b), y1 + 21, str(b), anchor="middle")
        for c in reversed(codes):
            pts = [(x(b), y(point[k])) for b, point in series[c].items()]
            path(c, pts)
            if c == "flame":
                for xx, yy in pts:
                    parts.append(
                        f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="3.2" fill="{colors[c]}" stroke="{bg}"/>'
                    )
    label(
        22,
        height - 11,
        "Target bitrate in kbps  ·  24 stereo clips  ·  Higher on each plot is better"
        + ("  ·  HE-AAC through 80 kbps" if not mp else ""),
        12,
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def speed_svg(rows, dark):
    bg, fg, muted, line = (
        ("#0d1117", "#f0f4f8", "#aebac9", "#303946")
        if dark
        else ("#ffffff", "#182331", "#536273", "#dde3ea")
    )
    colors = dict(
        zip(
            CODECS,
            ("#ff9500", "#aebacd", "#42d5b3", "#50b3ff", "#d2a3ff")
            if dark
            else ("#dc7000", "#58677b", "#007968", "#1169c6", "#893fc0"),
        )
    )
    entries = [
        (row[0], [float(cell.rstrip("×")) for cell in row[1:]]) for row in rows[1:]
    ]
    max_val = max(v for _, vals in entries for v in vals)
    step = 100 if max_val > 250 else 50
    hi = math.ceil(max_val / step) * step
    ticks = list(range(0, hi + 1, step))

    width = 880
    x0, x1 = 138, 816
    bar_h, bar_gap = 11, 4
    group_h = len(SPEED_CODECS) * bar_h + (len(SPEED_CODECS) - 1) * bar_gap
    group_gap = 18
    split_extra = 12
    top = 56

    ys = []
    cur_y = top
    divider_y = None
    for idx, (name, _) in enumerate(entries):
        if idx > 0 and "mono" in name and "stereo" in entries[idx - 1][0]:
            divider_y = cur_y - group_gap / 2 + split_extra / 2
            cur_y += split_extra
        ys.append(cur_y)
        cur_y += group_h + group_gap
    y_bot = ys[-1] + group_h + 6
    height = int(y_bot + 54)

    def x(v):
        return x0 + (x1 - x0) * (v / hi)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        "<title>Encoding speed in multiples of real time on Apple M6</title>",
        "<style>text{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;font-variant-numeric:tabular-nums}</style>",
        f'<rect width="{width}" height="{height}" fill="{bg}" rx="10"/>',
    ]

    def label(lx, ly, text, size=12, color=muted, weight=400, anchor="start"):
        parts.append(
            f'<text x="{lx:.2f}" y="{ly:.2f}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>'
        )

    for i, c in enumerate(SPEED_CODECS):
        lx = 24 + 160 * i
        parts.append(
            f'<rect x="{lx}" y="19" width="16" height="10" rx="2.5" fill="{colors[c]}"/>'
        )
        label(lx + 24, 29, CODECS[c], 14, fg, 600)

    for v in ticks:
        gx = x(v)
        parts.append(
            f'<path stroke="{line}" d="M{gx:.2f} {top - 6}V{y_bot:.2f}"/>'
        )
        label(gx, y_bot + 18, f"{v}×", 12, muted, 400, "middle")

    if divider_y is not None:
        parts.append(
            f'<path stroke="{line}" stroke-dasharray="4 4" d="M24 {divider_y:.2f}H{width - 24}"/>'
        )

    for (name, vals), gy in zip(entries, ys):
        label(x0 - 14, gy + group_h / 2 + 4.5, name, 13, fg, 600, "end")
        for j, (c, v) in enumerate(zip(SPEED_CODECS, vals)):
            by = gy + j * (bar_h + bar_gap)
            bw = max(2.0, x(v) - x0)
            parts.append(
                f'<rect x="{x0}" y="{by}" width="{bw:.2f}" height="{bar_h}" rx="3" fill="{colors[c]}"/>'
            )
            label(
                x0 + bw + 7,
                by + bar_h - 1.5,
                f"{v:.1f}×",
                11.5,
                fg if c == "flame" else muted,
                600 if c == "flame" else 400,
                "start",
            )

    label(
        22,
        height - 12,
        "Multiples of real time on Apple M6  ·  Median of 5 runs after warm-up  ·  Longer bars are faster",
        12,
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def tables(data):
    series = data["groups"]["all"]
    lines = [
        "| Target | Encoder | ViSQOL ↑ | CDPAM ×1,000 ↓ | LSD (dB) ↓ | Mag. NMR (dB) ↓ |",
        "|---:|:---|---:|---:|---:|---:|",
    ]
    for b in (64, 80):
        for c, name in CODECS.items():
            r = series[c][b]
            lines.append(
                f"| {b} kbps | {name} | {r['visqol']:.3f} | {r['cdpam']:.2f} | {r['lsd']:.2f} | {r['mag_nmr']:.2f} |"
            )
    lines += [
        "",
        "On the balanced set, FLAME’s combined estimate is **"
        + " and **".join(
            f"{series['flame'][b]['eq']:.0f} kbps** at {b} kbps" for b in (64, 80)
        )
        + " on the stock LAME scale.",
        "",
        "### How often does the previous FLAME score better than stock LAME?",
        "",
        "Each cell counts the clips where FLAME scored strictly better at the same bitrate. Ties are excluded. The interactive page also shows ties and losses and lets you choose a different comparison encoder.",
        "",
        "| Group | Target | Clips | ViSQOL | CDPAM | LSD | Mag. NMR |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in ("all", "library", "stereo_width", "feeds"):
        for b in (64, 80):
            cells = [str(data["paired"][g][b]["flame"][k][0]) for k in CROSS]
            lines.append(
                f"| {GROUPS[g]} | {b} kbps | {data['counts'][g]} | "
                + " | ".join(cells)
                + " |"
            )
    return "\n".join(lines)


def speed():
    targets = [("stereo", b) for b in (64, 80, 128)] + [("mono", b) for b in (48, 64)]
    groups = defaultdict(dict)
    for row in csv.DictReader((HERE / "timing.csv").open()):
        mode, rate = row["channels"], int(row["kbps"])
        codec, run = row["codec"], int(row["iteration"])
        elapsed, seconds = float(row["seconds"]), float(row["audio_seconds"])
        assert (mode, rate) in targets and codec in SPEED_CODECS
        assert seconds == (253 if mode == "stereo" else 92)
        assert math.isfinite(elapsed) and elapsed > 0
        group = groups[mode, rate, codec]
        assert run not in group
        group[run] = seconds / elapsed

    rows = [["Target", *[CODECS[c] for c in SPEED_CODECS]]]
    for mode, rate in targets:
        cells = [f"{rate} kbps {mode}"]
        for codec in SPEED_CODECS:
            runs = groups[mode, rate, codec]
            assert set(runs) == set(range(6)), (mode, rate, codec)
            median = statistics.median(runs[i] for i in range(1, 6))
            cells.append(f"{median:.1f}×")
        rows.append(cells)
    return rows


if __name__ == "__main__":
    publish(aggregate())
