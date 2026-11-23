"""Locks on the figure conventions: one baseline-marker scheme for every figure, a
vector copy beside every French raster, and no Type 3 fonts in the PDFs."""

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from benchmark_forecasting import config, plotting  # noqa: E402
from benchmark_forecasting.data import load_baselines  # noqa: E402

# Branches per star, by expertise level: a committee takes the count of the humans it is
# made of, so the reader reads the level off the marker and the group off the inline label.
EXPECTED_BRANCHES = {
    "Average Human": 3,
    "Skilled Generalist": 4,
    "Domain Expert": 5,
    "Top Performer": 6,
    "Committee of Average Humans": 3,
    "Committee of Skilled Generalists": 4,
    "Committee of Domain Experts": 5,
    "Committee of Top Performers": 6,
    "High School Qualifier": 5,
    "High School Top Performer": 6,
}


def test_baseline_markers_are_stars_numbered_by_expertise():
    markers = plotting._assign_marker_to_baselines(
        pd.DataFrame({"group": list(EXPECTED_BRANCHES)})
    )
    assert list(markers) == [(n, 1, 0) for n in EXPECTED_BRANCHES.values()]


@pytest.mark.parametrize("document_type", ["paper", "note"])
def test_the_marker_scheme_does_not_depend_on_the_document(document_type):
    """The note used to flatten every baseline to one star; both documents now agree."""
    style = plotting.PlotStyle(language="fr", document_type=document_type)
    observed = pd.DataFrame(
        {
            "benchmark": ["B"] * 3,
            "category": ["C"] * 3,
            "release_date": pd.to_datetime(["2024-01-01", "2024-07-01", "2025-01-01"]),
            "score": [0.2, 0.5, 0.7],
        }
    )
    forecast = pd.DataFrame(
        {
            "benchmark": ["B"] * 3,
            "category": ["C"] * 3,
            "release_date": pd.to_datetime(["2024-01-01", "2025-01-01", "2026-01-01"]),
            "mu_mean": [0.2, 0.7, 0.9],
            "mu_lower": [0.1, 0.6, 0.8],
            "mu_upper": [0.3, 0.8, 1.0],
        }
    )
    baselines = pd.DataFrame(
        {"benchmark": ["B", "B"], "group": ["Average Human", "Domain Expert"], "score": [0.4, 0.8]}
    )
    fig, ax = plotting.plot_forecasts_by_category(
        observed=observed, forecast=forecast, baselines=baselines,
        end_date=pd.Timestamp("2026-01-01"), category_name="C", plot_style=style,
    )
    # A star with n branches is a path of 2n + 1 vertices; the observed scores are circles.
    drawn = {len(c.get_paths()[0].vertices) for c in ax.collections if len(c.get_offsets())}
    plt.close(fig)
    expected = {2 * EXPECTED_BRANCHES[g] + 1 for g in baselines["group"]}
    assert expected <= drawn, (expected, drawn)


@pytest.mark.skipif(
    not (config.INPUT_DIR / config.BASELINES_FILE).exists(), reason="0_input not synced"
)
def test_every_group_in_the_synced_baselines_has_a_marker_and_a_label():
    groups = set(load_baselines()["group"].dropna())
    assert groups <= set(EXPECTED_BRANCHES), groups - set(EXPECTED_BRANCHES)
    markers = plotting._assign_marker_to_baselines(pd.DataFrame({"group": sorted(groups)}))
    assert "x" not in set(markers), "a group fell back to the unlabelled cross marker"


def test_save_figure_writes_the_vector_copy_in_an_svg_subfolder(tmp_path):
    fig = plt.figure()
    png = tmp_path / "fr" / "forecast_Biology_fr_note_cutoff20260907.png"
    plotting.save_figure(fig, png, dpi=50, also_svg=True)
    plt.close(fig)
    assert png.exists()
    svg = png.parent / "svg" / f"{png.stem}.svg"
    assert svg.exists() and svg.read_text(encoding="utf-8").lstrip().startswith("<?xml")


def test_save_figure_writes_no_svg_by_default(tmp_path):
    fig = plt.figure()
    png = tmp_path / "forecast_en_paper.pdf"
    plotting.save_figure(fig, png, dpi=50)
    plt.close(fig)
    assert png.exists() and not (png.parent / "svg").exists()


def test_asymptote_panels_split_the_ranking_top_to_bottom_then_left_to_right():
    """Two panels hold every benchmark once, the first one the highest asymptotes."""
    import arviz as az
    import numpy as np

    names = [f"B{i}" for i in range(5)]
    # Benchmark i has its asymptote near 0.8 + 0.04 i, so the ranking is B4, B3, ..., B0.
    draws = 0.8 + 0.04 * np.arange(5)[None, None, :] + np.zeros((1, 10, 5))
    idata = az.from_dict(posterior={"L": draws}, coords={"benchmark": names},
                         dims={"L": ["benchmark"]})
    fig, axes = plotting.plot_L_intervals(idata, n_columns=2)

    def top_to_bottom(ax):
        return [t.get_text() for t in ax.get_yticklabels()][::-1]

    assert len(axes) == 2
    assert top_to_bottom(axes[0]) + top_to_bottom(axes[1]) == ["B4", "B3", "B2", "B1", "B0"]
    # Same row pitch in both panels despite their different lengths.
    assert np.ptp(axes[0].get_ylim()) == np.ptp(axes[1].get_ylim())
    plt.close(fig)


def test_pdf_figures_embed_truetype_fonts(tmp_path):
    """NeurIPS and similar templates reject Type 3 fonts, matplotlib's PDF default."""
    plotting.PlotStyle(language="en", document_type="paper")
    fig, ax = plt.subplots()
    ax.set_title("Benchmark")
    path = tmp_path / "fig.pdf"
    fig.savefig(path)
    plt.close(fig)
    assert b"/Type3" not in path.read_bytes()


def test_a_long_legend_goes_beside_the_panel():
    """Cyber: the benchmarks of each evaluator under its title, the others last; a category that
    is not listed keeps its legend on the panel."""
    style = plotting.PlotStyle(language="en", document_type="paper")
    order = ["NL2Bash", "CAISI Cybench", "AISI CTF Suites - Expert", "Cybench", "Absent"]
    observed = pd.DataFrame({"benchmark": order[:4]})
    assert plotting._legend_outside_entries("Cyber", order, observed, style) == [
        (None, "UK AISI"), ("AISI CTF Suites - Expert", "CTF Expert"),
        (None, "US CAISI"), ("CAISI Cybench", "Cybench"),
        (None, "Other"), ("NL2Bash", "NL2Bash"), ("Cybench", "Cybench"),
    ]
    assert plotting._legend_outside_entries("Mathematics", order, observed, style) == []
    # No group: the benchmarks in the plot's order, without any title.
    names = [f"b{i}" for i in range(4)]
    assert plotting._legend_outside_entries(
        "Autonomous SWE", names, pd.DataFrame({"benchmark": names}), style
    ) == [(n, n) for n in names]


def _holdout_predictions(n_bench=12, per_bench=10, seed=0):
    """Synthetic holdout whose test points miss together within a benchmark, as real ones do:
    each benchmark's truths share a bias the predictions do not have."""
    import arviz as az
    import numpy as np
    import xarray as xr

    rng = np.random.default_rng(seed)
    n = n_bench * per_bench
    labels = np.repeat([f"b{i}" for i in range(n_bench)], per_bench)
    offset = np.repeat(rng.normal(0, 1, n_bench), per_bench)
    bias = np.repeat(rng.normal(0, 0.7, n_bench), per_bench)
    y_true = offset + bias + rng.normal(0, 1, n)
    y = offset[:, None, None] + rng.normal(0, 1, (n, 1, 400))
    pred = xr.Dataset(
        {"y": (("obs", "chain", "draw"), y), "y_true": (("obs",), y_true),
         "benchmark_label": (("obs",), labels)},
    )
    return az.InferenceData(predictions=pred)


def test_calibration_bands_contain_the_point_and_widen_when_benchmarks_cluster():
    idata = _holdout_predictions()
    cov = plotting.calibration_coverage(idata, n_points=10)
    assert ((cov["lower"] <= cov["observed"]) & (cov["observed"] <= cov["upper"])).all()
    # Resampling points instead of benchmarks ignores the shared offsets: narrower bands.
    pointwise = idata.copy()
    del pointwise.predictions["benchmark_label"]
    narrow = plotting.calibration_coverage(pointwise, n_points=10)
    assert (narrow["upper"] - narrow["lower"]).mean() < (cov["upper"] - cov["lower"]).mean()
    fig, _ = plotting.plot_calibration_curve(idata, n_points=10)
    plt.close(fig)


def test_calibration_legend_names_the_points_empirical():
    fig, ax = plotting.plot_calibration_curve(_holdout_predictions(), n_points=10)
    legend = ax.get_legend()
    texts = [t.get_text() for t in legend.get_texts()]
    assert texts == ["Empirical", "Perfect"]
    assert legend.legend_handles[1].get_linestyle() == "--"  # the diagonal is "Perfect"
    plt.close(fig)


def test_calibration_figures_state_the_holdout_cutoff():
    idata = _holdout_predictions()
    idata.predictions.attrs["holdout_cutoff"] = "2025-01-01"
    for language, want in (("en", "Train cutoff: Jan 2025"), ("fr", "Coupure : janv. 2025")):
        style = plotting.PlotStyle(language=language, document_type="paper")
        fig, ax = plotting.plot_calibration_curve(idata, n_points=10, plot_style=style)
        assert want in [t.get_text() for t in ax.texts]
        plt.close(fig)
