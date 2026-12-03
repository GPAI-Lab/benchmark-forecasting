"""The model respects the asymptote bounds and the cache key sees the inputs that matter."""

import os

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytest

from benchmark_forecasting import config
from benchmark_forecasting.data import prepare_dataset
from benchmark_forecasting.fit import (
    ConvergenceError,
    check_convergence,
    compact_idata,
    data_fingerprint,
    fit,
    n_divergent,
    prune_stale_fits,
    temporal_holdout,
    thin_cached_fits,
    thin_idata,
    widen_idata,
)
from benchmark_forecasting.model import SkewNormalTail, build_model, sampler_initvals


def _raw():
    dates = pd.date_range("2023-01-01", periods=8, freq="90D")
    frames = []
    for bench, hm, ceil in (
        ("Free", np.nan, np.nan),
        ("Human", 0.9, np.nan),
        ("Ceiled", np.nan, 0.95),
    ):
        frames.append(
            pd.DataFrame(
                {
                    "benchmark": bench,
                    "release_date": dates,
                    "score": np.linspace(0.1, 0.7, 8),
                    "model_version": [f"m{i}" for i in range(8)],
                    "lower_bound": 0.0,
                    "human_max": hm,
                    "ceiling": ceil,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_prior_draws_respect_the_pin_and_l_min():
    """Forward sampling ignores the truncation Potential; the floor is checked by MCMC below."""
    prepared = prepare_dataset(_raw(), top_n=3)
    model = build_model(prepared, config.ModelConfig())
    with model:
        prior = pm.sample_prior_predictive(draws=200, random_seed=1)
    L = prior.prior["L"]
    assert list(L.coords["benchmark"].values) == ["Ceiled", "Free", "Human"]
    assert np.allclose(L.sel(benchmark="Ceiled"), 0.95)
    assert float(L.sel(benchmark="Free").min()) >= 0.75
    assert "L_truncation" not in model.named_vars, "no normaliser by default"
    renorm = build_model(prepared, config.ModelConfig(L_floor_renormalised=True))
    assert "L_truncation" in renorm.named_vars


def test_without_rules_the_model_is_the_plain_scaled_beta():
    prepared = prepare_dataset(_raw(), top_n=3)
    cfg = config.ModelConfig(L_floor_observed=False, L_fixed_from_ceiling=False)
    model = build_model(prepared, cfg)
    assert "L_fixed" not in model.named_vars and "L_truncation" not in model.named_vars


def test_fingerprint_changes_with_scores_baselines_and_ceilings():
    prepared = prepare_dataset(_raw(), top_n=3)
    base = data_fingerprint(prepared)
    assert data_fingerprint(prepared.assign(score=prepared["score"] + 0.01)) != base
    assert data_fingerprint(prepared.assign(human_max=0.8)) != base
    assert data_fingerprint(prepared.assign(ceiling=1.0)) != base
    assert data_fingerprint(prepared.sample(frac=1, random_state=0)) == base, "order-free"


def test_a_short_sampling_respects_the_floor_and_keeps_the_log_likelihood():
    prepared = prepare_dataset(_raw(), top_n=3)
    cfg = config.ModelConfig()
    init = sampler_initvals(prepared, cfg)
    assert init["L_raw"][2] > (0.9 - cfg.L_min) / (1 - cfg.L_min), "Human starts above its floor"
    with build_model(prepared, cfg):
        idata = pm.sample(
            draws=5,
            tune=5,
            chains=1,
            initvals=init,
            progressbar=False,
            compute_convergence_checks=False,
            random_seed=1,
            idata_kwargs={"log_likelihood": True},
        )
    assert "log_likelihood" in idata.groups()
    assert float(idata.posterior["L"].sel(benchmark="Human").min()) >= 0.9


def test_the_nutpie_path_respects_the_floor_and_keeps_the_log_likelihood(tmp_path):
    """The default sampler gets the truncated L_raw's initial values too, and the fit keeps the
    pointwise log-likelihood the comparisons read."""
    prepared = prepare_dataset(_raw(), top_n=3)
    samp = config.SamplingConfig(draws=20, tune=50, seed=1, progressbar=False)
    assert samp.sampler == "nutpie"
    idata, _ = fit(prepared, config.ModelConfig(), samp, use_cache=False, fits_dir=tmp_path,
                   require_converged=False)
    assert "log_likelihood" in idata.groups() and "diverging" in idata.sample_stats
    assert float(idata.posterior["L"].sel(benchmark="Human").min()) >= 0.9


def test_fit_caches_under_the_given_folder_with_the_documented_name(tmp_path, capsys):
    """The cache file name carries the slug, the tag, the non-default sampling settings and the
    data fingerprint, and lands in `fits_dir`; a second call reloads it instead of sampling."""
    prepared = prepare_dataset(_raw(), top_n=3)
    cfg = config.ModelConfig()
    samp = config.SamplingConfig(draws=5, tune=5, target_accept=0.95, seed=1, progressbar=False)
    fits = tmp_path / "fits"
    sampled, _ = fit(prepared, cfg, samp, cache_tag="cutoff20260907", fits_dir=fits,
                     require_converged=False)
    expected = fits / (f"{cfg.slug}_cutoff20260907_ta95_n5t5_s1_nutpie"
                       f"_d{data_fingerprint(prepared)}.nc")
    assert expected.exists(), sorted(p.name for p in fits.iterdir())
    capsys.readouterr()
    reloaded, _ = fit(prepared, cfg, samp, cache_tag="cutoff20260907", fits_dir=fits,
                      require_converged=False)
    assert "Loading cached fit" in capsys.readouterr().out, "second call must reload the cache"
    assert [p.name for p in fits.iterdir()] == [expected.name]
    stored = az.from_netcdf(str(expected))
    assert stored.posterior["L"].dtype == np.float32
    assert stored.log_likelihood["y"].dtype == np.float32
    for idata in (sampled, reloaded):
        assert idata.posterior["L"].dtype == idata.log_likelihood["y"].dtype == np.float64
    np.testing.assert_array_equal(sampled.posterior["L"].values, reloaded.posterior["L"].values,
                                  err_msg="sampled and reloaded fits return the same draws")
    # A reloaded fit goes through the same guard as a sampled one: this toy fit, too short to
    # have converged, is refused unless the caller asks for it as it is.
    with pytest.raises(ConvergenceError, match=expected.name):
        fit(prepared, cfg, samp, cache_tag="cutoff20260907", fits_dir=fits)


def test_a_new_fit_deletes_the_same_fit_on_older_data(tmp_path):
    """Saving a fit removes its caches of other fingerprints, and only those."""
    prepared = prepare_dataset(_raw(), top_n=3)
    cfg = config.ModelConfig()
    samp = config.SamplingConfig(draws=5, tune=5, seed=1, progressbar=False)
    fits = tmp_path / "fits"
    fits.mkdir()
    stem = f"{cfg.slug}_cutoff20260907_n5t5_s1_nutpie"
    (fits / f"{stem}_d000000.nc").write_bytes(b"old data")
    (fits / f"{stem}_ta95_d000000.nc").write_bytes(b"another fit")
    fit(prepared, cfg, samp, cache_tag="cutoff20260907", fits_dir=fits, require_converged=False)
    assert sorted(p.name for p in fits.iterdir()) == sorted(
        [f"{stem}_d{data_fingerprint(prepared)}.nc", f"{stem}_ta95_d000000.nc"])


def test_prune_keeps_each_fits_last_used_cache(tmp_path):
    """Per fit the most recently used file stays; other fits and non-cache files are untouched."""
    files = {"a_s1_d111111.nc": 1, "a_s1_d222222.nc": 3, "a_s1_d333333.nc": 2,
             "b_d444444.nc": 1, "notes.nc": 1}
    for name, t in files.items():
        (tmp_path / name).write_bytes(b"x")
        os.utime(tmp_path / name, (t, t))
    assert [p.name for p in prune_stale_fits(tmp_path, dry_run=True)] == [
        "a_s1_d111111.nc", "a_s1_d333333.nc"]
    assert len(list(tmp_path.iterdir())) == 5, "a dry run deletes nothing"
    prune_stale_fits(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "a_s1_d222222.nc", "b_d444444.nc", "notes.nc"]


def test_temporal_holdout_files_its_cache_under_the_run_folder(tmp_path):
    raw = _raw()
    samp = config.SamplingConfig(draws=5, tune=5, seed=1, progressbar=False)
    fits = tmp_path / "fits"
    cutoff = pd.Timestamp(raw["release_date"].max()) - pd.Timedelta(days=200)
    idata = temporal_holdout(raw, cutoff_date=cutoff, cfg=config.ModelConfig(), samp=samp,
                             min_train_points=2, fits_dir=fits, require_converged=False)
    names = sorted(p.name for p in fits.iterdir())
    assert names and all(f"retro_{cutoff:%Y%m%d}_min2" in n for n in names), names
    assert "predictions" in idata.groups()


def test_marginal_priors_keep_the_hierarchical_means():
    """The independent model's marginalised priors (marginal.py) integrate to one and keep the
    mean the hierarchy implies: E[child] = E[hyper-mean] when no clamp binds."""
    from scipy import special

    from benchmark_forecasting import marginal
    from benchmark_forecasting.model import K_TABLE

    for tab, mean, logit in ((marginal.gamma_table(**K_TABLE), 0.005, False),
                             (marginal.L_raw_table(0.84, 0.08), 0.84, True)):
        y = tab.y0 + tab.h * np.arange(tab.f.size)
        x = special.expit(y) if logit else np.exp(y)
        py = np.exp(tab.f) * (x * (1 - x) if logit else x)
        mass = np.trapezoid(py, y)
        assert 0.99 < mass <= 1.001
        assert abs(np.trapezoid(py * x, y) / mass - mean) < 0.01 * mean


def test_the_quantile_coordinate_of_k_keeps_its_marginal_prior():
    """k = F^-1(Phi(z)) with z ~ N(0, 1) has the marginal prior of the table (to interpolation
    accuracy), the map is increasing, and the plateau of the left tail sits within z < -2."""
    from scipy import stats

    from benchmark_forecasting import marginal
    from benchmark_forecasting.model import K_TABLE

    tab, q = marginal.gamma_table(**K_TABLE), marginal.quantile_table(**K_TABLE)
    z = np.linspace(-5.5, 5.5, 200001)
    y = marginal._hermite(z, q.z0, q.h, q.y, q.m, symbolic=False)
    assert (np.diff(y) > 0).all()
    induced = stats.norm.logpdf(z) - np.log(np.gradient(y, z))
    diff = induced - marginal._log_density_y(tab, y)
    assert np.ptp(diff) < 0.01          # equal up to the normalising constant
    assert -2.2 < marginal.quantile_z(1e-8, q) < -1.9
    assert np.isclose(np.exp(y[np.searchsorted(z, marginal.quantile_z(0.005, q))]), 0.005,
                      rtol=1e-3)


def test_the_marginalised_independent_model_has_no_per_benchmark_hyperpriors():
    from dataclasses import replace

    prepared = prepare_dataset(_raw(), top_n=3)
    cfg = config.ModelConfig(joint=False)
    assert cfg.slug.endswith("_margq")
    model = build_model(prepared, cfg)
    names = {v.name for v in model.free_RVs}
    assert names == {"L_raw", "tau", "k_z", "alpha_raw", "xi_base", "s_neg"}
    point = model.initial_point()
    init = sampler_initvals(prepared, cfg)
    assert set(init) == {"L_raw", "k_z", "xi_base", "alpha_raw", "s_neg"}
    assert np.isfinite(model.compile_logp()(point))
    # the joint model ignores the flag
    assert replace(config.ModelConfig(), hyper_marginalised=True).slug == config.ModelConfig().slug


def _idata(chains=2, draws=8):
    rng = np.random.default_rng(0)
    diverging = np.zeros((chains, draws), dtype=bool)
    diverging[0, 1] = diverging[1, 2] = diverging[1, 3] = True  # all on dropped draws
    return az.from_dict(posterior={"L": rng.normal(size=(chains, draws, 3))},
                        log_likelihood={"y": rng.normal(size=(chains, draws, 5))},
                        sample_stats={"diverging": diverging})


def test_thinning_keeps_one_draw_in_four_and_the_full_divergence_count():
    """Every draw-indexed group is thinned alike, once, and the divergences of the whole run stay
    readable (a count over the kept draws would miss those that were dropped)."""
    idata = _idata()
    thinned = thin_idata(idata, 4)
    for group in ("posterior", "log_likelihood", "sample_stats"):
        assert thinned[group].sizes["draw"] == 2, group
    np.testing.assert_array_equal(thinned.posterior["L"].values,
                                  idata.posterior["L"].values[:, ::4])
    assert int(thinned.sample_stats["diverging"].sum()) == 0
    assert n_divergent(thinned) == n_divergent(idata) == 3
    assert thin_idata(thinned, 4) is thinned, "a thinned fit is not thinned again"


def test_cached_fits_are_thinned_in_place_once(tmp_path):
    """The migration rewrites a cache thinned and in float32 under its own name and date, and
    skips it after."""
    path = tmp_path / "a_s1_d123456.nc"
    _idata().to_netcdf(str(path))
    os.utime(path, (100, 100))
    assert thin_cached_fits(tmp_path, 4) == [path]
    reloaded = az.from_netcdf(str(path))
    assert reloaded.posterior.sizes["draw"] == 2 and n_divergent(reloaded) == 3
    assert reloaded.posterior["L"].dtype == reloaded.log_likelihood["y"].dtype == np.float32
    assert path.stat().st_mtime == 100, "thinning is not a use"
    assert thin_cached_fits(tmp_path, 4) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a_s1_d123456.nc"]


def test_a_thinned_float64_cache_is_compacted_too(tmp_path):
    """A cache thinned before the float32 storage is still rewritten, once."""
    path = tmp_path / "a_s1_d123456.nc"
    thin_idata(_idata(), 4).to_netcdf(str(path))
    assert thin_cached_fits(tmp_path, 4) == [path]
    assert az.from_netcdf(str(path)).posterior["L"].dtype == np.float32
    assert thin_cached_fits(tmp_path, 4) == []


def test_compact_and_widen_round_trip_to_float64_and_keep_attrs():
    """Storage rounds the posterior and log-likelihood to float32; reading widens them back,
    with the thinning attrs (the full divergence count) intact."""
    idata = thin_idata(_idata(), 4)
    stored = compact_idata(idata)
    assert stored.posterior["L"].dtype == np.float32
    assert stored.sample_stats["diverging"].dtype == bool
    back = widen_idata(stored)
    assert back.posterior["L"].dtype == back.log_likelihood["y"].dtype == np.float64
    np.testing.assert_allclose(back.posterior["L"].values, idata.posterior["L"].values, rtol=1e-7)
    assert n_divergent(back) == 3 and back.sample_stats.attrs["thin"] == 4
    assert compact_idata(stored) is stored and widen_idata(idata) is idata


def test_widening_rebuilds_alpha_that_float32_rounded_to_one():
    """alpha = alpha_raw + 1 rounds to exactly 1 in float32 when alpha_raw is tiny; the widened
    posterior has alpha > 1 again, so 1 / (1 - alpha) stays finite."""
    import xarray as xr

    raw_alpha = np.array([[1.2e-10, 0.5, 3.0]])
    post = xr.Dataset({"alpha_raw": (("chain", "draw"), raw_alpha),
                       "alpha": (("chain", "draw"), raw_alpha + 1.0)})
    stored = compact_idata(az.InferenceData(posterior=post))
    assert stored.posterior["alpha"].values[0, 0] == 1.0  # the float32 rounding
    back = widen_idata(stored)
    assert back.posterior["alpha"].dtype == np.float64
    assert (back.posterior["alpha"].values > 1.0).all()
    np.testing.assert_allclose(back.posterior["alpha"].values, raw_alpha + 1.0, rtol=1e-7)

def test_the_accelerating_clock_reduces_to_calendar_time_at_gamma_zero():
    """Same mu at gamma = 0, a faster clock after CLOCK_REF otherwise, and its own cache name."""
    prepared = prepare_dataset(_raw(), top_n=3)
    cal = build_model(prepared, config.ModelConfig())
    acc_cfg = config.ModelConfig(clock="accelerating")
    acc = build_model(prepared, acc_cfg)
    assert "accel" in acc_cfg.slug and "accel" not in config.ModelConfig().slug
    point = cal.initial_point()
    # mu as a function of the value variables (compiling the random variable would draw them).
    mu_cal = cal.compile_fn(cal.replace_rvs_by_values([cal["mu"]])[0], inputs=cal.value_vars,
                            on_unused_input="ignore")(point)
    mu_acc_fn = acc.compile_fn(acc.replace_rvs_by_values([acc["mu"]])[0],
                               inputs=acc.value_vars, on_unused_input="ignore")
    for gamma in (0.0, 1e-7):
        mu_acc = mu_acc_fn({**point, "clock_gamma": np.array(gamma)})
        assert np.allclose(mu_acc, mu_cal, rtol=1e-6)
    # A positive gamma speeds the clock up after 2025: the latest scores sit further from tau.
    assert not np.allclose(mu_acc_fn({**point, "clock_gamma": np.array(0.5)}), mu_cal)
    logp = acc.compile_logp()({**point, "clock_gamma": np.array(0.0)})
    dlogp = acc.compile_dlogp()({**point, "clock_gamma": np.array(0.0)})
    assert np.isfinite(logp) and np.all(np.isfinite(dlogp)), "the Taylor branch keeps gradients"


def test_the_logistic_clock_integrates_its_speed_and_tends_to_the_exponential():
    """Closed form against a numerical integral; phi -> 0 gives the exponential clock."""
    import pytensor
    import pytensor.tensor as pt
    from scipy.integrate import quad

    from benchmark_forecasting.model import _clock

    d, g, f = pt.dvector("d"), pt.dscalar("g"), pt.dscalar("f")
    logistic = pytensor.function([d, g, f], _clock(d, g, f))
    expo = pytensor.function([d, g], _clock(d, g))
    days = np.array([-2500.0, -400.0, 0.0, 1e-3, 365.0, 2000.0])
    for r, phi in ((0.3, 0.2), (-0.15, 0.4), (0.3, 0.05), (1e-7, 0.3), (0.3, 0.97)):
        def speed(u, phi=phi, r=r):
            return 365.25 / (phi + (1 - phi) * np.exp(-r * u))

        want = [quad(speed, 0, x / 365.25)[0] for x in days]
        assert np.allclose(logistic(days, r, phi), want, rtol=1e-6, atol=1e-6)
    assert np.allclose(logistic(days, 0.25, 1e-9), expo(days, 0.25), rtol=1e-6)
    assert np.allclose(logistic(days, 0.0, 0.2), days)
    # phi -> 1 is calendar time whatever the rate (the reason the model samples r, not gamma).
    assert np.allclose(logistic(days, 0.5, 1 - 1e-9), days, rtol=1e-6)


def test_the_logistic_clock_model_has_finite_gradients_and_its_own_cache_name():
    prepared = prepare_dataset(_raw(), top_n=3)
    cfg = config.ModelConfig(clock="logistic")
    assert "logiclock" in cfg.slug
    model = build_model(prepared, cfg)
    point = model.initial_point()
    assert "clock_phi_logodds__" in point
    for r in (0.0, 0.2, -0.2):
        p = {**point, "clock_r": np.array(r)}
        assert np.isfinite(model.compile_logp()(p))
        assert np.all(np.isfinite(model.compile_dlogp()(p)))


def test_the_numpy_clock_matches_the_model_clock_and_inverts_it():
    import pytensor
    import pytensor.tensor as pt

    from benchmark_forecasting.model import _clock, calendar_days, clock_days

    d, g, f = pt.dvector("d"), pt.dscalar("g"), pt.dscalar("f")
    logistic = pytensor.function([d, g, f], _clock(d, g, f))
    expo = pytensor.function([d, g], _clock(d, g))
    days = np.array([-2500.0, -400.0, 0.0, 1e-3, 365.0, 2000.0])
    for rate in (0.25, -0.1, 0.0, 1e-8):
        assert np.allclose(clock_days(days, rate), expo(days, rate), rtol=1e-9)
        assert np.allclose(calendar_days(clock_days(days, rate), rate), days, atol=1e-6)
        for phi in (0.05, 0.2, 0.6):
            c = clock_days(days, rate, phi)
            assert np.allclose(c, logistic(days, rate, phi), rtol=1e-9)
            assert np.allclose(calendar_days(c, rate, phi), days, atol=1e-6)
    # A slowing clock has a bounded future: past it, the calendar day is +inf.
    assert np.isinf(calendar_days(365.25 / 0.5 + 1.0, -0.5))
    assert np.isinf(calendar_days(1e6, -0.5, 0.2))


def test_the_skew_normal_is_pymcs_density_with_a_gradient_finite_in_the_far_tail():
    """Same density as scipy's skew-normal and same draws as `pm.SkewNormal`; the gradient is
    finite 60 sd from the curve on either side and at any skewness, where PyMC's log(1 + erf)
    gives 0 / 0 (a score 41.5 sd above the starting curve trapped three chains of four)."""
    import pytensor
    import pytensor.tensor as pt
    from scipy import stats

    value, alpha = pt.dvectors("value", "alpha")
    logp = pm.logp(SkewNormalTail.dist(mu=0.5, sigma=0.02, alpha=alpha), value)
    fn = pytensor.function([value, alpha], [logp, *pytensor.grad(logp.sum(), [value, alpha])])
    z = np.array([-60.0, -45.0, -37.68, -5.0, -1.0, 0.0, 0.5, 3.0, 37.68, 45.0, 60.0])
    for a in (-3.5, -1.0, 0.0, 2.0):
        out, d_value, d_alpha = fn(0.5 + 0.02 * z, np.full_like(z, a))
        np.testing.assert_allclose(out, stats.skewnorm.logpdf(z, a) - np.log(0.02), rtol=1e-12)
        assert np.isfinite(d_value).all() and np.isfinite(d_alpha).all(), a
    # the far tail's slope against a finite difference: d/dv log f at alpha z = -45
    h = 1e-7
    up, down = (fn(np.array([0.5 + 0.02 * 45.0 + e]), np.array([-1.0]))[0][0] for e in (h, -h))
    slope = fn(np.array([0.5 + 0.02 * 45.0]), np.array([-1.0]))[1][0]
    np.testing.assert_allclose(slope, (up - down) / (2 * h), rtol=1e-6)
    draws = [pm.draw(d.dist(mu=0.5, sigma=0.1, alpha=-2.0, size=6), random_seed=3)
             for d in (SkewNormalTail, pm.SkewNormal)]
    np.testing.assert_array_equal(*draws, err_msg="posterior predictive draws are PyMC's")
    model = build_model(prepare_dataset(_raw(), top_n=3), config.ModelConfig())
    assert isinstance(model["y"].owner.op, type(SkewNormalTail.rv_op)), "the model's likelihood"


def test_a_fit_whose_chains_disagree_is_refused():
    """`check_convergence` passes chains that agree, skips a variable that never moves and
    raises on a fit with one chain apart (or too short for an r-hat) unless told to only flag
    it; the comparison is at two decimals."""
    rng = np.random.default_rng(0)
    chains, draws = 4, 500
    good = {"k": rng.normal(size=(chains, draws, 3)), "L": np.ones((chains, draws, 2))}
    diverging = np.zeros((chains, draws), dtype=bool)
    diverging[0, :10] = True
    idata = az.from_dict(posterior=good, sample_stats={"diverging": diverging})
    diag = check_convergence(idata, "toy")
    assert diag["max_rhat"] < 1.02 and diag["max_rhat_var"] == "k"
    assert (diag["n_divergent"], diag["n_draws"], diag["divergent_share"]) == (10, 2000, 0.005)

    stuck = {"k": good["k"].copy(), "L": good["L"]}
    stuck["k"][3, :, 1] += 5.0  # one chain somewhere else on one benchmark
    bad = az.from_dict(posterior=stuck, sample_stats={"diverging": diverging})
    with pytest.raises(ConvergenceError, match="toy has NOT CONVERGED"):
        check_convergence(bad, "toy")
    real = check_convergence(bad, "toy", require=False)["max_rhat"]
    assert real > 1.5
    # the bound is compared at two decimals: the r-hat's own rounding passes, 0.01 less does not
    assert check_convergence(bad, "toy", max_rhat=round(real, 2))["max_rhat"] == real
    with pytest.raises(ConvergenceError):
        check_convergence(bad, "toy", max_rhat=round(real, 2) - 0.01)
    short = az.from_dict(posterior={"k": rng.normal(size=(4, 2, 3))})
    assert np.isnan(check_convergence(short, "toy", require=False)["max_rhat"])
    with pytest.raises(ConvergenceError):  # too short for an r-hat: cannot be certified
        check_convergence(short, "toy")


def test_a_refused_fit_can_be_named_in_the_environment_and_only_that_one(monkeypatch):
    rng = np.random.default_rng(0)
    draws = rng.normal(size=(4, 500, 3))
    draws[3, :, 1] += 5.0
    bad = az.from_dict(posterior={"k": draws})
    monkeypatch.setenv("BF_ALLOW_NONCONVERGED", "other_fit,logistic_independent_normal")
    assert check_convergence(bad, "logistic_independent_normal_x.nc")["max_rhat"] > 1.5
    with pytest.raises(ConvergenceError):
        check_convergence(bad, "harvey_independent_normal_x.nc")
    monkeypatch.setenv("BF_ALLOW_NONCONVERGED", "")
    with pytest.raises(ConvergenceError):
        check_convergence(bad, "logistic_independent_normal_x.nc")


def test_the_independent_variants_sample_at_their_own_seed():
    """Full-data and holdout fits of the independent variants share one seed, the joint ones
    keep the default; the seed is in the cache name, so no cache of the other seed is reused."""
    for cfg in config.ALL_MODEL_CONFIGS.values():
        want = 42 if cfg.joint else config.INDEPENDENT_SEED
        assert config.sampling_for(cfg).seed == config.holdout_sampling_for(cfg).seed == want
    assert config.INDEPENDENT_SEED != 42


def test_a_holdout_seed_override_applies_to_its_clock_and_cutoff_only():
    joint_calendar = config.ModelConfig(joint=True, clock="calendar")
    joint_accelerating = config.ModelConfig(joint=True, clock="accelerating")
    assert config.holdout_sampling_for(joint_calendar, "2026-01-01").seed == 43
    assert config.holdout_sampling_for(joint_calendar, "2025-01-01").seed == 42
    assert config.holdout_sampling_for(joint_calendar).seed == 42
    assert config.holdout_sampling_for(joint_accelerating, "2026-01-01").seed == 42
