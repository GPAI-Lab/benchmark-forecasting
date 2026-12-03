"""Figures of the NeurIPS 2026 poster, drawn at their printed size (font sizes are real points).

Everything is read from the camera-ready run (cutoff 20261001), so the poster shows the numbers
of the published paper: the per-benchmark table, the sensitivity results and the cache of the
main fit. Nothing is sampled.

    uv run python 4_writeups/poster_NeurIPS/make_figures.py

Writes SVG (text as outlines, so the poster does not depend on installed fonts) and a PNG
preview of each figure into `figures/`:

- hero_*: share of the benchmarks saturated over time (posterior median and 80% interval) above
  the per-category timeline of saturation dates, on one time axis;
- robustness: share saturated by 2030 for the 8 model variants and 3 saturation thresholds;
- holdout: where the held-out scores fell against the 80% interval, at three training cutoffs;
- paper_*: the paper's own vector figures, converted from PDF;
- eq_*: the model equations, typeset by LaTeX;
- qr_*: QR codes (needs `segno`: `uv run --with segno python ...`; skipped when absent).
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

import benchmark_forecasting  # noqa: E402, F401  (loads the package, hence its fit module)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CUTOFF = "20261001"
OUTS = ROOT / f"3_outputs/cutoff{CUTOFF}"
FIG = HERE / "figures"

DATA_CUTOFF = pd.Timestamp("2026-10-01")
TARGET = pd.Timestamp("2030-01-01")
PAPER_URL = "https://neurips.cc/virtual/2026/poster/140041"
CODE_URL = "https://github.com/GPAI-Lab/benchmark-forecasting"

# The lab's colours, as in benchmark_forecasting.plotting.PlotStyle.
NAVY, GOLD, GOLD_DARK = "#0e294c", "#d4af37", "#9a7a16"
MUTED, SOFT, GRID, PAST = "#5b6876", "#9aa7b6", "#dfe5ec", "#eef2f7"

SECURITY = {"Cyber", "Biology", "Chemistry", "Autonomous SWE"}
SHORT = {
    "Trivia & Commonsense QA": "Trivia & commonsense QA",
    "Core AGI Progress": "AGI progress",
    "Advanced Language and Writing": "Language & writing",
    "Domain Specific Questions": "Domain knowledge",
    "Multimodal Understanding": "Multimodal",
    "Agentic Computer Use": "Agentic computer use",
    "General Reasoning": "General reasoning",
    "Autonomous SWE": "Autonomous SWE & AI R&D",
}
LATE_LABELS = {
    "FrontierMath Erdos": "FrontierMath Erdős",
    "DeepResearch Bench": "DeepResearch Bench",
    "CL-bench": "CL-bench",
}

MM = 1 / 25.4  # inches per millimetre
PT_PER_MM = 72 / 25.4

for _f in Path.home().glob("Library/Fonts/Montserrat-*.ttf"):
    font_manager.fontManager.addfont(str(_f))
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "path",
    "text.color": NAVY,
    "axes.edgecolor": NAVY,
    "figure.facecolor": "none",
    "axes.facecolor": "none",
})
HEAD = {"fontfamily": "Montserrat"}


def _save(fig, name: str, folder: Path | None = None) -> None:
    folder = folder or FIG
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.svg")
    fig.savefig(folder / f"{name}.png", dpi=60, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def _days(ts) -> float:
    return float(np.datetime64(pd.Timestamp(ts), "D").astype(int))


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def load_details() -> pd.DataFrame:
    """Supp. Table 8 of the paper: one row per benchmark, with its saturation date."""
    path = OUTS / f"sensitivity/benchmark_details_cutoff{CUTOFF}.csv"
    return pd.read_csv(path, parse_dates=["sat_median", "sat_lower", "sat_upper"])


def saturation_draws(details: pd.DataFrame) -> np.ndarray:
    """Saturation date of every benchmark at every posterior draw, in days since 1970.

    Same computation as `evaluate.saturation_dates` (the Harvey curve reaches 95% of its range
    at tau + z*/k), kept per draw so that the share saturated can be followed through time.
    The cache does not hold the benchmarks' first frontier dates, from which tau is counted;
    they are recovered from the published table, whose `sat_median_days` is that date plus the
    median crossing time. The result is then checked against the table and the headline.
    """
    fit_mod = sys.modules["benchmark_forecasting.fit"]
    (path,) = (OUTS / "fits").glob(f"harvey_joint_skew_Lobs_Lceil_Lb1_cutoff{CUTOFF}_nutpie_d*.nc")
    post = fit_mod.widen_idata(az.from_netcdf(path)).posterior
    if any("clock" in v for v in post.data_vars):
        raise ValueError("This script assumes calendar time; use evaluate.crossing_days.")

    def stack(name: str) -> np.ndarray:
        return post[name].stack(sample=("chain", "draw")).transpose("benchmark", "sample").values

    k, tau, alpha = stack("k"), stack("tau"), stack("alpha")
    z_star = -np.log((1.0 - np.power(0.95, 1.0 - alpha)) / (1.0 - alpha))
    t_star = tau + z_star / k

    names = [str(b) for b in post["k"].coords["benchmark"].values]
    table = details.set_index("benchmark").reindex(names)
    start = table["sat_median_days"].to_numpy() - np.median(t_star, axis=1)
    if np.abs(start - np.round(start)).max() > 1e-3:
        raise ValueError("First frontier dates not recovered: the cache is not the table's fit.")
    draws = np.round(start)[:, None] + t_star

    # The published 80% intervals, to the day, and the published headline.
    for q, col in ((10, "sat_lower"), (90, "sat_upper")):
        got = np.round(np.percentile(draws, q, axis=1)).astype("int64").astype("datetime64[D]")
        if not (got == table[col].to_numpy().astype("datetime64[D]")).all():
            raise ValueError(f"{col} of the table not reproduced from the cache.")
    share = (draws <= _days(TARGET)).mean(axis=0)
    published = json.loads(
        (OUTS / f"sensitivity/ablation_results_cutoff{CUTOFF}.json").read_text()
    )["Harvey Joint (skew)"]
    if not np.allclose(
        [np.median(share), *np.percentile(share, [10, 90])],
        [published["median"], *published["ci80"]],
    ):
        raise ValueError("Headline share saturated by 2030 not reproduced from the cache.")
    return pd.DataFrame(draws, index=names)


def share_over_time(draws: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Posterior median and 80% interval of the share of benchmarks saturated by each date."""
    values = draws.to_numpy()
    rows = []
    for d in dates:
        share = (values <= _days(d)).mean(axis=0)
        rows.append((np.median(share), *np.percentile(share, [10, 90])))
    return pd.DataFrame(rows, index=dates, columns=["median", "lower", "upper"])


# --------------------------------------------------------------------------------------------
# Hero: share saturated over time, above the timeline by category
# --------------------------------------------------------------------------------------------


def _swarm_levels(x_mm: np.ndarray, diameter: float, max_level: int) -> np.ndarray:
    """Vertical level of each dot (0, +1, -1, +2, ...) so that dots of a row do not overlap.

    Dots are placed from left to right on the first level whose last dot is far enough; when
    every level is taken the least crowded one is used, and the dots overlap a little.
    """
    order = [0]
    for i in range(1, max_level + 1):
        order += [i, -i]
    last = {lv: -np.inf for lv in order}
    levels = np.zeros(len(x_mm), dtype=int)
    for i in np.argsort(x_mm):
        free = [lv for lv in order if x_mm[i] - last[lv] >= diameter]
        lv = free[0] if free else min(order, key=lambda v: last[v])
        levels[i] = lv
        last[lv] = x_mm[i]
    return levels


def hero(
    name: str,
    details: pd.DataFrame,
    shares: pd.DataFrame,
    *,
    width: float,
    height: float,
    label_width: float = 152.0,
    curve_share: float = 0.40,
    base: float = 24.0,
) -> None:
    """The poster's main figure; `width`, `height` and `label_width` in millimetres.

    `base` is the size of the category and tick labels in points; the callouts scale with it.
    """
    x0, x1 = pd.Timestamp("2022-01-01"), pd.Timestamp("2030-11-01")
    right, top, bottom, gap = 6.0, 15.0, 14.0, 7.0
    plot_w = width - label_width - right
    plot_h = height - top - bottom - gap
    h_curve = plot_h * curve_share
    h_rows = plot_h - h_curve

    fig = plt.figure(figsize=(width * MM, height * MM))
    ax_c = fig.add_axes([label_width / width, (bottom + h_rows + gap) / height,
                         plot_w / width, h_curve / height])
    ax_r = fig.add_axes([label_width / width, bottom / height, plot_w / width, h_rows / height],
                        sharex=ax_c)
    mm_per_day = plot_w / (x1 - x0).days

    for ax in (ax_c, ax_r):
        ax.axvspan(x0, DATA_CUTOFF, color=PAST, zorder=0, lw=0)
        ax.axvline(DATA_CUTOFF, color=GOLD, lw=3.2, zorder=2)
        ax.axvline(TARGET, color=NAVY, lw=2.4, ls=(0, (5, 4)), zorder=2)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=1.0, zorder=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

    # --- Share saturated over time -----------------------------------------------------------
    past = shares.index <= DATA_CUTOFF
    future = shares.index >= DATA_CUTOFF
    ax_c.fill_between(shares.index, 100 * shares.lower, 100 * shares.upper, color=NAVY,
                      alpha=0.16, lw=0, zorder=3)
    ax_c.plot(shares.index[past], 100 * shares["median"][past], color=NAVY, lw=4.2, zorder=4,
              solid_capstyle="round")
    ax_c.plot(shares.index[future], 100 * shares["median"][future], color=NAVY, lw=4.2,
              ls=(0, (2.2, 1.6)), zorder=4)
    ax_c.fill_between(shares.index, 0, 100 * shares["median"], color=NAVY, alpha=0.05, lw=0,
                      zorder=2)
    ax_c.set_ylim(0, 118)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_yticklabels(["0%", "", "50%", "", "100%"], fontsize=base * 0.92, color=MUTED)
    ax_c.grid(axis="y", color=GRID, lw=1.0)
    ax_c.spines["bottom"].set_visible(False)
    plt.setp(ax_c.get_xticklabels(), visible=False)
    fig.text((label_width - 26) / width, (bottom + h_rows + gap + h_curve * 0.50) / height,
             "Share of the\n98 benchmarks\nsaturated", ha="right", va="center",
             fontsize=base * 1.08, fontweight="bold", linespacing=1.12)

    def at(ts) -> float:
        return 100 * float(shares["median"].loc[pd.Timestamp(ts)])

    now, end = at(DATA_CUTOFF), at(TARGET)
    lo, hi = (100 * float(shares[c].loc[TARGET]) for c in ("lower", "upper"))
    for ts, val in ((DATA_CUTOFF, now), (TARGET, end)):
        ax_c.scatter([ts], [val], s=(base * 0.62) ** 2, color="white", edgecolor=NAVY,
                     linewidth=3.2, zorder=6, clip_on=False)
    ax_c.annotate(f"{now:.0f}%", (DATA_CUTOFF, now), xytext=(-base * 0.75, base * 0.15),
                  textcoords="offset points", ha="right", va="bottom", fontsize=base * 1.9,
                  fontweight="bold", **HEAD)
    ax_c.annotate("already saturated\nat the data cutoff", (DATA_CUTOFF, now),
                  xytext=(-base * 5.4, base * 0.35), textcoords="offset points", ha="right",
                  va="bottom", fontsize=base * 0.92, color=MUTED, linespacing=1.1)
    ax_c.annotate(f"{end:.0f}%", (TARGET, end), xytext=(-base * 0.9, -base * 0.5),
                  textcoords="offset points", ha="right", va="top", fontsize=base * 3.3,
                  fontweight="bold", color=NAVY, **HEAD)
    ax_c.annotate(f"by 2030\n80% CI: {lo:.0f}–{hi:.0f}%", (TARGET, end),
                  xytext=(-base * 0.9, -base * 3.75), textcoords="offset points", ha="right",
                  va="top", fontsize=base * 0.92, color=MUTED, linespacing=1.15)

    for ts in ("2028-01-01", "2029-01-01"):
        ax_c.scatter([pd.Timestamp(ts)], [at(ts)], s=(base * 0.36) ** 2, color=NAVY, zorder=6)
        ax_c.annotate(f"{at(ts):.0f}%", (pd.Timestamp(ts), at(ts)), xytext=(0, base * 0.5),
                      textcoords="offset points", ha="center", va="bottom", fontsize=base,
                      fontweight="bold", **HEAD)

    y_lab = 1 - (top - 4.5) / height
    for ts, text, colour in ((DATA_CUTOFF, "Data cutoff · Oct 2026", GOLD_DARK),
                             (TARGET, "2030", NAVY)):
        x_fig = (label_width + (ts - x0).days * mm_per_day) / width
        fig.text(x_fig, y_lab, text, ha="center", va="bottom", fontsize=base * 1.05,
                 fontweight="bold", color=colour)
    ax_c.text(DATA_CUTOFF - pd.Timedelta(days=round(4 / mm_per_day)), 111, "OBSERVED",
              ha="right", va="center", fontsize=base * 0.66, color=MUTED, fontweight="bold")
    ax_c.text(DATA_CUTOFF + pd.Timedelta(days=round(4 / mm_per_day)), 111, "FORECAST",
              ha="left", va="center", fontsize=base * 0.66, color=MUTED, fontweight="bold")

    # --- Timeline by category ----------------------------------------------------------------
    order = details.groupby("category")["sat_median"].max().sort_values().index.tolist()
    pitch = h_rows / (len(order) + 0.35)
    dot = min(4.9, pitch * 0.30)  # dot diameter in millimetres
    step = dot * 1.0 / pitch  # level spacing in row units
    for i, cat in enumerate(order):
        sub = details[details.category == cat].sort_values("sat_median")
        security = cat in SECURITY
        colour = NAVY if security else SOFT
        x_mm = (sub.sat_median - x0).dt.days.to_numpy() * mm_per_day
        levels = _swarm_levels(x_mm, dot * 0.94, max_level=1)
        ax_r.plot([sub.sat_median.min(), sub.sat_median.max()], [i, i], lw=dot * PT_PER_MM * 2.5,
                  color=colour, alpha=0.13, solid_capstyle="round", zorder=2)
        ax_r.scatter(sub.sat_median, i - levels * step, s=(dot * PT_PER_MM) ** 2, color=colour,
                     edgecolor="white", linewidth=1.1, zorder=4)
        fig.text((label_width - 5) / width,
                 (bottom + h_rows - (i + 0.5 + 0.175) * pitch) / height,
                 f"{SHORT.get(cat, cat)}  ({len(sub)})", ha="right", va="center",
                 fontsize=base, color=NAVY if security else MUTED,
                 fontweight="bold" if security else "normal")
        for (_, row), lv in zip(sub.iterrows(), levels, strict=True):
            if row.benchmark in LATE_LABELS:
                ax_r.annotate(LATE_LABELS[row.benchmark], (row.sat_median, i - lv * step),
                              xytext=(-dot * PT_PER_MM * 0.85, 0), textcoords="offset points",
                              ha="right", va="center", fontsize=base * 0.8, color=MUTED,
                              style="italic")
    ax_r.set_ylim(len(order) - 0.5 + 0.35, -0.5)
    ax_r.set_yticks([])
    ax_r.set_xlim(x0, x1)
    ax_r.xaxis.set_major_locator(mdates.YearLocator())
    ax_r.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_r.tick_params(axis="x", labelsize=base, colors=MUTED, pad=base * 0.3)
    ax_r.spines["bottom"].set_color("#c5ccd4")

    # Key, in the empty lower-left corner of the timeline.
    key_x = x0 + pd.Timedelta(days=round(7 / mm_per_day))
    key_dx = pd.Timedelta(days=round(dot * 1.2 / mm_per_day))
    rows = [(NAVY, "security-critical category", "bold", NAVY),
            (SOFT, "other category", "normal", MUTED)]
    for j, (colour, text, weight, ink) in enumerate(rows):
        y = len(order) - 2.55 + j * 0.92
        ax_r.scatter([key_x], [y], s=(dot * PT_PER_MM) ** 2, color=colour, edgecolor="white",
                     linewidth=1.1, zorder=4)
        ax_r.text(key_x + key_dx, y, text, ha="left", va="center", fontsize=base * 0.82,
                  color=ink, fontweight=weight)
    ax_r.text(key_x - key_dx * 0.45, len(order) - 2.55 + 2 * 0.92 + 0.05,
              "one dot per benchmark: posterior median\ndate of reaching 95% of its score range",
              ha="left", va="center", fontsize=base * 0.8, color=MUTED, linespacing=1.15)
    _save(fig, name)


# --------------------------------------------------------------------------------------------
# Robustness and temporal holdout
# --------------------------------------------------------------------------------------------


def robustness(name: str, *, width: float = 300.0, height: float = 150.0,
               base: float = 20.0) -> None:
    """Share saturated by 2030 under the 8 variants and 3 thresholds (Supp. Table 3)."""
    res = json.loads((OUTS / f"sensitivity/ablation_results_cutoff{CUTOFF}.json").read_text())
    variants = [
        ("Harvey Joint (skew)", "Harvey · joint · skew"),
        ("Harvey Joint (normal)", "Harvey · joint · normal"),
        ("Harvey Independent (skew)", "Harvey · indep. · skew"),
        ("Harvey Independent (normal)", "Harvey · indep. · normal"),
        ("Logistic Joint (skew)", "Logistic · joint · skew"),
        ("Logistic Joint (normal)", "Logistic · joint · normal"),
        ("Logistic Independent (skew)", "Logistic · indep. · skew"),
        ("Logistic Independent (normal)", "Logistic · indep. · normal"),
    ]
    left, right, top, bottom = 118.0, 5.0, 17.0, 14.0
    fig = plt.figure(figsize=(width * MM, height * MM))
    ax = fig.add_axes([left / width, bottom / height, (width - left - right) / width,
                       (height - top - bottom) / height])
    marks = {"t90": ("o", "white", "90%"), "t95": ("o", NAVY, "95%"), "t99": ("D", "white", "99%")}
    size = (base * 0.62) ** 2
    lowest = 1.0
    for i, (key, label) in enumerate(variants):
        main = i == 0
        if main:
            ax.axhspan(i - 0.5, i + 0.5, color=GOLD, alpha=0.20, lw=0, zorder=0)
        lo, hi = res[key]["t95"]["ci80"]
        ax.plot([100 * lo, 100 * hi], [i, i], color=NAVY, lw=2.4, zorder=2,
                solid_capstyle="round")
        for t, (marker, face, _) in marks.items():
            value = res[key][t]["median"]
            lowest = min(lowest, value)
            ax.scatter([100 * value], [i], s=size * (0.8 if marker == "D" else 1.0),
                       marker=marker, facecolor=face, edgecolor=NAVY, linewidth=2.2, zorder=3)
        fig.text((left - 4) / width,
                 (bottom + (height - top - bottom) * (1 - (i + 0.5) / len(variants))) / height,
                 label + ("  (main)" if main else ""), ha="right", va="center",
                 fontsize=base * 0.95, fontweight="bold" if main else "normal",
                 color=NAVY if main else MUTED)
    ax.set_ylim(len(variants) - 0.5, -0.5)
    ax.set_xlim(79, 101.2)
    ax.set_xticks([80, 85, 90, 95, 100])
    ax.set_xticklabels(["80%", "", "90%", "", "100%"], fontsize=base * 0.95, color=MUTED)
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, lw=1.0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=base * 0.3)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c5ccd4")
    # Legend above the axes, laid out by hand to stay on one line.
    y = 1 - 7.0 / height
    fig.text(4 / width, y, "Saturation threshold", ha="left", va="center", fontsize=base * 0.9,
             color=MUTED)
    x = 4 + base * 0.9 * 0.50 * len("Saturation threshold") / PT_PER_MM + 6
    for t in ("t90", "t95", "t99"):
        marker, face, text = marks[t]
        fig.add_artist(plt.Line2D([x / width], [y], marker=marker, markerfacecolor=face,
                                  markeredgecolor=NAVY, markeredgewidth=2.2,
                                  markersize=base * (0.52 if marker == "D" else 0.6),
                                  linestyle="none", transform=fig.transFigure))
        fig.text((x + 4.5) / width, y, text, ha="left", va="center", fontsize=base * 0.9,
                 fontweight="bold")
        x += 27
    fig.text(1 - right / width, y, "— 80% CI", ha="right", va="center", fontsize=base * 0.9,
             color=MUTED)
    print(f"  lowest share over the 24 cells: {100 * lowest:.1f}%")
    _save(fig, name)


def holdout(name: str, *, width: float = 300.0, height: float = 92.0,
            base: float = 20.0) -> None:
    """Held-out scores inside, above and below the 80% interval (Supp. Table 6)."""
    path = OUTS / f"sensitivity/retrodiction_horizons_min5_cutoff{CUTOFF}.csv"
    table = pd.read_csv(path, parse_dates=["cutoff"]).sort_values("cutoff", ascending=False)
    left, right, top, bottom = 118.0, 5.0, 15.0, 3.0
    fig = plt.figure(figsize=(width * MM, height * MM))
    ax = fig.add_axes([left / width, bottom / height, (width - left - right) / width,
                       (height - top - bottom) / height])
    parts = [("below", "#b9c3cf", NAVY), ("inside", NAVY, "white"), ("above", GOLD, NAVY)]
    for i, row in enumerate(table.itertuples()):
        widths = {"below": row.frac_below_interval, "above": row.frac_above_interval}
        widths["inside"] = 1 - widths["below"] - widths["above"]
        x = 0.0
        for key, colour, ink in parts:
            w = 100 * widths[key]
            ax.barh(i, w, left=x, height=0.62, color=colour, lw=0)
            if w >= 7:
                ax.text(x + w / 2, i, f"{w:.0f}%", ha="center", va="center",
                        fontsize=base * 0.95, fontweight="bold", color=ink)
            x += w
        y = (bottom + (height - top - bottom) * (1 - (i + 0.5) / len(table))) / height
        fig.text((left - 4) / width, y + 3.9 / height, f"Trained before {row.cutoff.year}",
                 ha="right", va="center", fontsize=base * 0.95, fontweight="bold")
        fig.text((left - 4) / width, y - 4.3 / height,
                 f"{row.n_benchmarks} benchmarks · {row.n_test} scores", ha="right",
                 va="center", fontsize=base * 0.88, color=MUTED)
    ax.axvline(10, color="white", lw=0)  # keeps the axis from 0 to 100
    ax.set_xlim(0, 100)
    ax.set_ylim(len(table) - 0.5, -0.5)
    ax.axis("off")
    y = 1 - 6.5 / height
    x = left
    for text, colour in (("below", "#b9c3cf"), ("inside the 80% interval", NAVY),
                         ("above", GOLD)):
        fig.add_artist(plt.Rectangle((x / width, y - 2.6 / height), 5.2 / width, 5.2 / height,
                                     color=colour, transform=fig.transFigure, lw=0))
        fig.text((x + 7.5) / width, y, text, ha="left", va="center", fontsize=base * 0.85,
                 color=MUTED)
        x += 7.5 + base * 0.85 * 0.50 * len(text) / PT_PER_MM + 9
    _save(fig, name)


# --------------------------------------------------------------------------------------------
# Paper figures, equations, QR codes
# --------------------------------------------------------------------------------------------


def paper_figures() -> None:
    """The paper's vector figures as SVG (glyphs become outlines)."""
    sources = {
        "paper_cyber": f"forecasts/forecast_Cyber_en_paper_cutoff{CUTOFF}.pdf",
        "paper_swe": f"forecasts/forecast_Autonomous_SWE_en_paper_cutoff{CUTOFF}.pdf",
        "paper_biology": f"forecasts/forecast_Biology_en_paper_cutoff{CUTOFF}.pdf",
        "paper_agentic": f"forecasts/forecast_Agentic_Computer_Use_en_paper_cutoff{CUTOFF}.pdf",
        "paper_math": f"forecasts/forecast_Mathematics_en_paper_cutoff{CUTOFF}.pdf",
        "paper_agi": f"forecasts/forecast_Core_AGI_Progress_en_paper_cutoff{CUTOFF}.pdf",
        "paper_asymmetry": f"high_level/asymmetry_en_paper_cutoff{CUTOFF}.pdf",
        "paper_calibration": (
            f"calibration/calibration_harvey_joint_skew_en_paper_cutoff{CUTOFF}.pdf"
        ),
    }
    FIG.mkdir(exist_ok=True)
    for name, rel in sources.items():
        subprocess.run(["pdftocairo", "-svg", str(OUTS / rel), str(FIG / f"{name}.svg")],
                       check=True)
    print("converted", len(sources), "paper figures")


EQUATIONS = {
    "eq_curve": (
        r"\mu_i(t) = \ell_i + (L_i - \ell_i)\left[1 - (1 - \alpha_i)\,"
        r"e^{-k_i(t - \tau_i)}\right]^{\frac{1}{1-\alpha_i}}"
    ),
    "eq_likelihood": (
        r"y_i(t) \sim \mathrm{SkewNormal}\!\left(\mu_i(t),\ \xi_i(t),\ s_i\right),"
        r"\qquad s_i \le 0"
    ),
    "eq_hierarchy": (
        r"k_i \sim \mathrm{Gamma}(k_\mu, k_\sigma),\quad "
        r"L_i \sim \mathrm{Beta}(\mu_L, \sigma_L)\ \text{on}\ [0.75,\,1],\quad "
        r"\alpha_i,\ \xi_i,\ s_i \sim \text{shared hyperpriors}"
    ),
}


def equations(items: dict[str, str] | None = None, folder: Path | None = None) -> None:
    """Model equations typeset by LaTeX in the lab's navy, as SVG outlines."""
    items = items or EQUATIONS
    folder = folder or FIG
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name, tex in items.items():
            source = (
                "\\documentclass[border=1pt]{standalone}\n"
                "\\usepackage{amsmath,amssymb,xcolor}\n"
                "\\definecolor{navy}{HTML}{0E294C}\n"
                f"\\begin{{document}}\\color{{navy}}$\\displaystyle {tex}$\\end{{document}}\n"
            )
            (Path(tmp) / f"{name}.tex").write_text(source)
            subprocess.run(["pdflatex", "-interaction=batchmode", f"{name}.tex"], cwd=tmp,
                           check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["pdftocairo", "-svg", f"{tmp}/{name}.pdf",
                            str(folder / f"{name}.svg")], check=True)
    print("typeset", len(items), "equations")


def qr_codes() -> None:
    """QR codes to the paper's NeurIPS page and to the repository."""
    try:
        import segno
    except ImportError:
        print("segno not installed: QR codes skipped (uv run --with segno python ...)")
        return
    FIG.mkdir(exist_ok=True)
    for name, url in (("qr_paper", PAPER_URL), ("qr_code", CODE_URL)):
        segno.make(url, error="q").save(str(FIG / f"{name}.svg"), dark=NAVY, light=None,
                                         border=0, xmldecl=False, svgns=True, scale=10)
    print("wrote QR codes")


def main() -> None:
    details = load_details()
    draws = saturation_draws(details)
    dates = pd.date_range("2022-01-01", "2030-11-01", freq="MS")
    shares = share_over_time(draws, dates)
    for ts in (DATA_CUTOFF, "2028-01-01", "2029-01-01", TARGET):
        row = shares.loc[pd.Timestamp(ts)]
        print(f"  share saturated by {pd.Timestamp(ts).date()}: {100 * row['median']:.1f}% "
              f"[{100 * row['lower']:.1f}, {100 * row['upper']:.1f}]")
    hero("hero_center", details, shares, width=672, height=282)
    hero("hero_wide", details, shares, width=926, height=388, base=28, label_width=178)
    hero("hero_band", details, shares, width=1344, height=318, base=25, label_width=160,
         curve_share=0.42)
    robustness("robustness", width=318, height=124, base=22)
    holdout("holdout", width=318, height=86, base=22)
    paper_figures()
    equations()
    qr_codes()


if __name__ == "__main__":
    main()
