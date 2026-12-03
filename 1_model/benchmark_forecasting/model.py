"""The hierarchical sigmoid model: one curve per benchmark, shared hyperpriors when joint."""

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from pymc.distributions.continuous import SkewNormalRV
from pymc.distributions.dist_math import check_parameters
from pymc.distributions.transforms import Interval

from benchmark_forecasting.config import ModelConfig
from benchmark_forecasting.data import _ensure_constant_per_benchmark, asymptote_bounds
from benchmark_forecasting.marginal import (
    L_raw_table,
    gamma_table,
    hermite_logp,
    neg_skew_table,
    quantile_log_x,
    quantile_table,
    quantile_z,
)

# The marginal priors of an independent model with its hyperpriors integrated out
# (cfg.hyper_marginalised): the tables, keyed on the hyperprior constants of build_model.
K_TABLE = dict(mean=0.005, sd=0.002, sigma_scale=0.005, clamp=False, x_lo=1e-30, x_hi=0.2)
ALPHA_TABLE = dict(mean=1.5, sd=0.5, sigma_scale=0.5, clamp=False, x_lo=1e-4, x_hi=30.0)


# The shared clocks (cfg.clock): reference date where clock time runs at calendar speed,
# chosen inside the data so k keeps the scale of its calendar prior; the prior sd of the
# acceleration rate gamma in 2025 (per year; 0.3 lets the speed vary by e^{+-0.6} over two
# years); and, for the logistic clock, the Beta prior on phi, the share of its maximum speed the
# clock had reached in 2025 (1/phi is the ceiling on the speed-up). Beta(2, 9): phi between 0.1
# and 0.3 judged credible (59 %), 0.5 or more unlikely (1 %), a pure exponential (phi < 0.05)
# not excluded (9 %); median ceiling x6. The logistic clock samples the early rate r of its
# log-speed rather than gamma = r (1 - phi): with gamma held, phi -> 1 sends r = gamma / (1 - phi)
# to infinity and the clock to a step at CLOCK_REF, a flat region where two of four nutpie chains
# stalled at step size 1e-4 (2026-11-20). With r held, phi -> 1 is calendar time. r ~ N(0, 0.35)
# gives gamma a prior sd of 0.29, close to the accelerating clock's.
CLOCK_REF = pd.Timestamp("2025-01-01")
CLOCK_GAMMA_SD = 0.3
CLOCK_R_SD = 0.35
CLOCK_PHI_ALPHA, CLOCK_PHI_BETA = 2.0, 9.0


def _ratio(x, fn, series):
    """fn(x) / x, with a Taylor series near x = 0 where the ratio is 0/0; the safe denominator
    keeps the gradient of the unused branch finite."""
    small = pt.abs(x) < 1e-4
    x_safe = pt.switch(small, 1.0, x)
    return pt.switch(small, series(x), fn(x_safe) / x_safe)


def _clock(days, rate, phi=None):
    """Clock time in days at `days` since CLOCK_REF, the integral of the clock's speed s.

    Exponential (phi None): s = exp(gamma y), rate = gamma, y in years, clock
    (exp(gamma y) - 1) / gamma. Logistic: s = 1 / (phi + (1 - phi) exp(-r y)), rate = r, the
    log-speed's early rate; it grows at gamma = r (1 - phi) in 2025 and the speed tends to
    1 / phi. The clock is log(1 + phi (exp(r y) - 1)) / (phi r), the exponential one at phi = 0
    and calendar time at phi = 1. Both are written as products of ratios that stay finite as the
    rate or phi go to 0.
    """
    y = days / 365.25
    expm1_rel = (pt.expm1, lambda x: 1.0 + x / 2.0 + x**2 / 6.0)
    if phi is None:
        return days * _ratio(rate * y, *expm1_rel)
    z = rate * y
    w = phi * pt.expm1(z)  # > -phi > -1 for any sign of gamma
    log1p_rel = _ratio(w, pt.log1p, lambda x: 1.0 - x / 2.0 + x**2 / 3.0)
    return days * _ratio(z, *expm1_rel) * log1p_rel


def _np_ratio(x, fn, series):
    """NumPy twin of `_ratio`."""
    x = np.asarray(x, dtype=float)
    small = np.abs(x) < 1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(small, series(x), fn(np.where(small, 1.0, x)) / np.where(small, 1.0, x))


_EXPM1_REL = (np.expm1, lambda x: 1.0 + x / 2.0)
_LOG1P_REL = (np.log1p, lambda x: 1.0 - x / 2.0)


def clock_days(days, gamma, phi=None):
    """NumPy twin of `_clock`: clock time at `days` calendar days since CLOCK_REF.

    `gamma` is the exponential clock's rate, or the logistic clock's early rate r when `phi` is
    given (the parameters of `build_model`: clock_gamma, or clock_r and clock_phi). Arrays
    broadcast.
    """
    days = np.asarray(days, dtype=float)
    z = gamma * days / 365.25
    if phi is None:
        return days * _np_ratio(z, *_EXPM1_REL)
    w = phi * np.expm1(z)
    return days * _np_ratio(z, *_EXPM1_REL) * _np_ratio(w, *_LOG1P_REL)


def calendar_days(clock, gamma, phi=None):
    """Inverse of `clock_days`: the calendar day (since CLOCK_REF) the clock reaches `clock`.

    +inf where a slowing clock (negative rate) never gets there: its total time to come is
    bounded, 365.25 / -gamma for the exponential.
    """
    clock = np.asarray(clock, dtype=float)
    u = gamma * clock / 365.25
    with np.errstate(divide="ignore", invalid="ignore"):
        if phi is None:
            out = clock * _np_ratio(u, *_LOG1P_REL)
            reachable = u > -1.0
        else:
            # y = log1p(expm1(phi r c) / phi) / r, as a product of ratios finite at r = 0.
            v = np.expm1(phi * u) / phi
            out = clock * _np_ratio(phi * u, *_EXPM1_REL) * _np_ratio(v, *_LOG1P_REL)
            reachable = v > -1.0
    return np.where(reachable, out, np.inf)


def _log_ndtr(x):
    """log Phi(x), the standard normal log-CDF, with a gradient finite at any x.

    Below -1 it is written with the scaled complementary error function,
    log(erfcx(-x / sqrt 2) / 2) - x^2 / 2, whose derivative stays finite however far in the tail;
    each branch is fed a harmless value on the other's side, so the unused one cannot turn the
    gradient into 0 * inf (erfcx of a negative argument overflows beyond x = 37.7).
    """
    tail = pt.lt(x, -1.0)
    x_tail = pt.switch(tail, x, -1.0)
    x_body = pt.switch(tail, -1.0, x)
    return pt.switch(
        tail,
        pt.log(pt.erfcx(-x_tail / np.sqrt(2.0)) / 2.0) - x_tail**2 / 2.0,
        pt.log1p(-pt.erfc(x_body / np.sqrt(2.0)) / 2.0),
    )


class _SkewNormalTailRV(SkewNormalRV):
    """PyMC's skew-normal random variable (same draws, same random stream) under a type of its
    own, so that `SkewNormalTail`'s log-density is dispatched to it alone and `pm.SkewNormal`
    keeps PyMC's."""


class SkewNormalTail(pm.SkewNormal):
    """`pm.SkewNormal` with a log-density whose gradient is finite at any distance from the curve.

    The density is PyMC's, 2 phi(z) Phi(alpha z) / sigma with z = (value - mu) / sigma. PyMC
    writes log Phi as log(1 + erf(alpha z / sqrt 2)), and PyTensor keeps its value finite by
    switching to an expansion at alpha z = -37.68, where erfc underflows. Just before that
    switch the gradient nutpie compiles is undefined (NaN and infinite entries, which nutpie
    treats as an error) over a thin band, with a finite gradient on both sides.

    A score 37 sd above its curve does not occur near the posterior, but one can start beyond
    the band: at the sampler's starting point every curve still has the prior's growth rate and
    inflection date. On the 2026-11-18 data the first TriviaQA score (0.712 on day 0, the curve
    still at the lower bound and the noise at its floor) starts 41.5 sd above the logistic curve,
    against 20.6 sd for the worst point of the 2026-10-01 data and 24.8 sd under the Harvey
    curve, which start on the near side. A trajectory that steps into the band is a divergence
    and nutpie shortens the step, soon too short to step over it: three chains of four of the
    logistic joint skew-normal fit stayed in front of the band, that score at alpha z = -37.68
    (6,000 divergent transitions of 8,000, r-hat 3.5, at target acceptance 0.9, 0.95 and 0.99
    alike). With `_log_ndtr` the four chains reach the posterior within 100 warmup iterations
    (no divergent transition in 8,000 draws, r-hat 1.007).
    """

    rv_type = _SkewNormalTailRV
    rv_op = _SkewNormalTailRV()

    def logp(value, mu, sigma, alpha):
        z = (value - mu) / sigma
        res = (np.log(2.0) - 0.5 * np.log(2.0 * np.pi) - pt.log(sigma) - 0.5 * z**2
               + _log_ndtr(alpha * z))
        return check_parameters(res, sigma > 0, msg="sigma > 0")


def _xi_table(top_n: int) -> dict:
    return dict(mean=0.05 + top_n / 50, sd=0.02, sigma_scale=0.05, clamp=True, x_lo=1e-5, x_hi=2.0)


def sampler_initvals(prepared: pd.DataFrame, cfg: ModelConfig) -> dict[str, np.ndarray]:
    """Initial values for ``pm.sample``: L_raw starts inside its truncated interval.

    The default initial point is the Beta's mean, which the Interval transform maps to -inf for a
    benchmark whose floor lies above it. Passed at sampling time rather than stored on the variable
    so the model keeps its pointwise log-likelihood.
    """
    bounds = asymptote_bounds(prepared, cfg)
    floor_raw = np.clip(
        (bounds["L_floor"].to_numpy(dtype=float) - cfg.L_min) / (1 - cfg.L_min), 0, 1
    )
    floor_raw = np.where(bounds["L_fixed"].notna().to_numpy(), 0.0, floor_raw)
    mu_raw = (cfg.L_prior_mu - cfg.L_min) / (1.0 - cfg.L_min)
    init = {"L_raw": np.where(mu_raw > floor_raw, mu_raw, (floor_raw + 1.0) / 2.0)}
    if marginalised(cfg):
        # The variables carrying the marginal priors start where the hierarchical model
        # starts: k (through its quantile coordinate), xi and alpha at their hyperprior means,
        # s at -1 (its truncated normal's starting point). At s = -3.5 the numba gradient of the
        # skew-normal likelihood was NaN on MMLU at the start (log Phi of a very negative
        # argument), and nutpie refused it.
        n = len(floor_raw)
        init["k_z"] = np.full(n, float(quantile_z(K_TABLE["mean"], quantile_table(**K_TABLE))))
        init["xi_base"] = np.full(n, _xi_table(cfg.top_n)["mean"])
        if cfg.sigmoid == "harvey":
            init["alpha_raw"] = np.full(n, ALPHA_TABLE["mean"])
        if cfg.skew:
            init["s_neg"] = np.full(n, 1.0)
    return init


def L_raw_sigma_b1(mu):
    """The largest sd of a Beta of mean `mu` whose b = (1 - mu) kappa stays >= 1 (a hair below,
    so rounding cannot cross it): kappa = mu (1 - mu) / sd^2 - 1 >= 1 / (1 - mu), i.e.
    sd <= (1 - mu) sqrt(mu / (2 - mu)). Works on numpy arrays and pytensor tensors."""
    return (1 - mu) * (mu / (2 - mu)) ** 0.5 * (1 - 1e-6)


def marginalised(cfg: ModelConfig) -> bool:
    """Whether build_model integrates the per-benchmark hyperpriors out (independent only)."""
    return cfg.hyper_marginalised and not cfg.joint


def build_model(prepared: pd.DataFrame, cfg: ModelConfig) -> pm.Model:
    """Build the PyMC model for the frontier points of ``prepared`` (see ``data.prepare_dataset``).

    The upper asymptote L of each benchmark is a Beta draw rescaled to [L_min, 1] around a shared
    (or, when independent, per-benchmark) mean, floored at the best performance observed on it,
    human baseline or model score (``data.asymptote_bounds``), and pinned where a ceiling is known.
    Pinned benchmarks keep an unused Beta draw so the coordinates stay uniform; a latent child with
    no likelihood attached carries no information about its parents, so the hyperposterior is
    untouched. Sample with ``sampler_initvals``: the default initial point of a truncated benchmark
    can sit below its floor.
    """
    required = {"benchmark", "score", "lower_bound", "days", "days_mid"}
    missing = required - set(prepared.columns)
    if missing:
        raise ValueError(f"build_model: missing required columns: {sorted(missing)}")

    _ensure_constant_per_benchmark(prepared, "lower_bound")

    bench_idx, bench_names = pd.factorize(prepared["benchmark"], sort=True)
    d = prepared.assign(benchmark_idx=bench_idx).reset_index(drop=True)
    bounds = asymptote_bounds(prepared, cfg).reindex([str(b) for b in bench_names])

    coords = {"benchmark": bench_names, "obs": np.arange(len(d))}

    joint = cfg.joint
    top_n = cfg.top_n
    marg = marginalised(cfg)
    if marg and cfg.L_floor_renormalised:
        raise ValueError("hyper_marginalised does not implement L_floor_renormalised")

    with pm.Model(coords=coords) as model:
        # Upper asymptote L: scaled Beta
        L_min, L_max = cfg.L_min, 1.0
        L_range = L_max - L_min

        # A Beta(mu, sigma) exists only for sigma < sqrt(mu * (1 - mu)).  The
        # benchmark-level sigma is clamped below, but the hyperprior's own sigma is
        # part of the model specification: silently shrinking it would misreport the
        # prior in the sensitivity analysis, so an invalid combination is an error.
        _mu_raw = (cfg.L_prior_mu - L_min) / L_range
        _sd_raw = cfg.L_prior_sd / L_range
        _sd_max = np.sqrt(_mu_raw * (1 - _mu_raw))
        if not 0 < _mu_raw < 1:
            raise ValueError(
                f"L_prior_mu={cfg.L_prior_mu} must lie strictly between L_min={cfg.L_min} and 1."
            )
        if _sd_raw >= _sd_max:
            raise ValueError(
                f"L_prior_sd={cfg.L_prior_sd} is too large for L_min={cfg.L_min}: the Beta "
                f"hyperprior on L_raw_mu requires L_prior_sd < {_sd_max * L_range:.4f}."
            )

        # Floored Beta: the population Beta on [L_min, 1], restricted per benchmark to [floor, 1]
        # by an Interval transform.  By default the density is not renormalised, so the shared
        # parameters keep describing the asymptotes themselves; cfg.L_floor_renormalised adds the
        # 1 - CDF(floor) normaliser of a proper truncated Beta as a Potential.  Built by hand
        # because pm.Truncated on the same model made NUTS diverge on nearly every draw.
        # Pinned benchmarks get no floor: their draw is unused.
        is_fixed = bounds["L_fixed"].notna().to_numpy()
        floor_raw = (bounds["L_floor"].to_numpy(dtype=float) - L_min) / L_range
        floor_raw = np.where(is_fixed, 0.0, np.clip(floor_raw, 0.0, 1.0 - 1e-6))
        if marg:
            # Independent model, hyperpriors integrated out (marginal.py): L_raw carries the
            # marginal of the floored Beta; the uniform only supplies the [floor, 1] interval.
            L_raw = pm.Uniform("L_raw", lower=floor_raw, upper=1.0, dims="benchmark")
            pm.Potential("L_raw_prior", pt.sum(hermite_logp(
                pt.log(L_raw) - pt.log1p(-L_raw),
                L_raw_table(_mu_raw, _sd_raw, b_min1=cfg.L_beta_b_min1))))
        else:
            L_raw_mu = pm.Beta(
                "L_raw_mu",
                mu=(cfg.L_prior_mu - L_min) / L_range,
                sigma=cfg.L_prior_sd / L_range,
                dims=None if joint else "benchmark",
            )
            sd0 = cfg.L_prior_sd / L_range
            if cfg.L_beta_b_min1:
                # b >= 1 (no density spike at L = 1, see config.L_beta_b_min1): the half-normal
                # prior of sigma truncated to [0, L_raw_sigma_b1(mu)] and renormalised, written
                # as a fraction u of that bound. A clamp min(sigma, bound) gave the prior a flat
                # stretch above the bound and a kink at it: one chain of four of the 2026-10-02
                # main fit sat there, every draw divergent.
                bound = L_raw_sigma_b1(L_raw_mu)
                L_raw_sigma_u = pm.Uniform("L_raw_sigma_u", 0.0, 1.0,
                                           dims=None if joint else "benchmark")
                L_raw_sigma = pm.Deterministic("L_raw_sigma", bound * L_raw_sigma_u,
                                               dims=None if joint else "benchmark")
                pm.Potential("L_raw_sigma_prior", pt.sum(
                    pm.logp(pm.HalfNormal.dist(sigma=sd0), L_raw_sigma) + pt.log(bound)
                    - pt.log(pt.erf(bound / (sd0 * np.sqrt(2.0))))))
                # bound < sqrt(mu (1 - mu)), so the Beta is always valid.
                L_raw_sigma_safe = L_raw_sigma
            else:
                L_raw_sigma = pm.HalfNormal(
                    "L_raw_sigma", sigma=sd0, dims=None if joint else "benchmark",
                )
                # Clamp sigma so that Beta(mu, sigma) stays valid: sigma < sqrt(mu*(1-mu)).
                L_raw_sigma_safe = pm.math.minimum(
                    L_raw_sigma, pm.math.sqrt(L_raw_mu * (1 - L_raw_mu)) - 1e-4)
            L_raw = pm.Beta(
                "L_raw",
                mu=L_raw_mu,
                sigma=L_raw_sigma_safe,
                dims="benchmark",
                default_transform=Interval(
                    bounds_fn=lambda *_: (pt.constant(floor_raw), pt.constant(1.0))
                ),
            )
        floored = np.flatnonzero(floor_raw > 0)
        if cfg.L_floor_renormalised and floored.size:
            kappa = L_raw_mu * (1 - L_raw_mu) / L_raw_sigma_safe**2 - 1
            a, b = L_raw_mu * kappa, (1 - L_raw_mu) * kappa
            if not joint:
                a, b = a[floored], b[floored]
            pm.Potential("L_truncation", -pt.sum(pt.log1p(-pt.betainc(a, b, floor_raw[floored]))))
        L_free = L_min + L_range * L_raw

        if is_fixed.any():
            fixed_vals = bounds["L_fixed"].fillna(0.0).to_numpy(dtype=float)
            L_fixed_data = pm.Data("L_fixed", fixed_vals, dims="benchmark")
            L_is_fixed = pm.Data("L_is_fixed", is_fixed.astype(float), dims="benchmark")
            L = pm.Deterministic(
                "L", L_is_fixed * L_fixed_data + (1.0 - L_is_fixed) * L_free, dims="benchmark"
            )
        else:
            L = pm.Deterministic("L", L_free, dims="benchmark")

        # Lower bound l per benchmark (fixed data)
        l_per_bench = d.groupby("benchmark_idx")["lower_bound"].first().to_numpy()
        lower = pm.Data("l", l_per_bench, dims="benchmark")

        # Inflection point (tau) centered at observed midpoint
        days_mid = d.groupby("benchmark_idx")["days_mid"].first().to_numpy()
        tau = pm.Gumbel("tau", mu=days_mid, beta=365 * 2, dims="benchmark")

        # Indexing / covariates
        t = pm.Data("t_obs", d["days"].to_numpy(), dims="obs")
        idx = pm.Data("idx_obs", d["benchmark_idx"].to_numpy(), dims="obs")

        # Growth rate
        if marg:
            # Sampled in its prior's quantile coordinate (marginal.quantile_table): the same prior,
            # without the plateau of the left tail in log k that traps a chain at k = 0.
            k_z = pm.Normal("k_z", 0.0, 1.0, dims="benchmark")
            k = pm.Deterministic(
                "k", pt.exp(quantile_log_x(k_z, quantile_table(**K_TABLE))), dims="benchmark"
            )
        else:
            k_mu = pm.Gamma("k_mu", mu=0.005, sigma=0.002, dims=None if joint else "benchmark")
            k_sigma = pm.HalfNormal("k_sigma", sigma=0.005, dims=None if joint else "benchmark")
            k = pm.Gamma("k", mu=k_mu, sigma=k_sigma, dims="benchmark")

        if cfg.clock in ("accelerating", "logistic"):
            # Shared clock g (see _clock): k is the growth rate per day of clock time, which
            # equals a calendar day at CLOCK_REF.
            origin_days = (
                d.groupby("benchmark_idx")["release_date"].min() - CLOCK_REF
            ).dt.days.to_numpy()
            origin = pm.Data("clock_origin", origin_days, dims="benchmark")
            if cfg.clock == "logistic":
                phi = pm.Beta("clock_phi", alpha=CLOCK_PHI_ALPHA, beta=CLOCK_PHI_BETA)
                rate = pm.Normal("clock_r", mu=0.0, sigma=CLOCK_R_SD)
                pm.Deterministic("clock_gamma", rate * (1.0 - phi))
            else:
                phi = None
                rate = pm.Normal("clock_gamma", mu=0.0, sigma=CLOCK_GAMMA_SD)
            logits = k[idx] * (
                _clock(t + origin[idx], rate, phi) - _clock(tau[idx] + origin[idx], rate, phi)
            )
        elif cfg.clock == "calendar":
            logits = k[idx] * (t - tau[idx])
        else:
            raise ValueError(f"Unsupported clock: {cfg.clock}")

        # Sigmoid family
        if cfg.sigmoid == "logistic":
            sigmoid = pm.math.sigmoid(logits)
        elif cfg.sigmoid == "harvey":
            if marg:
                alpha_raw = pm.HalfFlat("alpha_raw", dims="benchmark")
                pm.Potential("alpha_raw_prior", pt.sum(hermite_logp(
                    pt.log(alpha_raw), gamma_table(**ALPHA_TABLE))))
            else:
                alpha_raw_mu = pm.Gamma(
                    "alpha_raw_mu", mu=1.5, sigma=0.5, dims=None if joint else "benchmark"
                )
                alpha_raw_sigma = pm.HalfNormal(
                    "alpha_raw_sigma", sigma=0.5, dims=None if joint else "benchmark"
                )
                alpha_raw = pm.Gamma(
                    "alpha_raw", mu=alpha_raw_mu, sigma=alpha_raw_sigma, dims="benchmark"
                )
            alpha = pm.Deterministic("alpha", alpha_raw + 1.0, dims="benchmark")

            base = pm.math.maximum(1 - (1 - alpha[idx]) * pm.math.exp(-logits), 1e-10)
            sigmoid = pm.math.exp(1 / (1 - alpha[idx]) * pm.math.log(base))
        else:
            raise ValueError(f"Unsupported sigmoid: {cfg.sigmoid}")

        mu = pm.Deterministic("mu", lower[idx] + (L[idx] - lower[idx]) * sigmoid, dims="obs")

        # Heteroscedastic noise: increases away from bounds
        if marg:
            xi_base = pm.HalfFlat("xi_base", dims="benchmark")
            pm.Potential("xi_base_prior", pt.sum(hermite_logp(
                pt.log(xi_base), gamma_table(**_xi_table(top_n)))))
        else:
            xi_base_mu = pm.Gamma(
                "xi_base_mu",
                mu=0.05 + top_n / 50,
                sigma=0.02,
                dims=None if joint else "benchmark",
            )
            xi_base_sigma = pm.HalfNormal(
                "xi_base_sigma", sigma=0.05, dims=None if joint else "benchmark"
            )
            # Clamp sigma so that Gamma(mu, sigma) stays valid (alpha = (mu/sigma)^2 > 0).
            xi_base_sigma_safe = pm.math.minimum(xi_base_sigma, xi_base_mu - 1e-6)
            xi_base = pm.Gamma(
                "xi_base", mu=xi_base_mu, sigma=xi_base_sigma_safe, dims="benchmark"
            )

        variance_shape = pm.math.sqrt(pm.math.maximum((mu - lower[idx]) * (L[idx] - mu), 0.0))
        max_variance = (L[idx] - lower[idx]) / 2.0
        noise_factor = variance_shape / pm.math.maximum(max_variance, 1e-10)

        xi = pm.math.maximum(0.01 + xi_base[idx] * noise_factor, 1e-6)

        if cfg.skew:
            # Skewness (negative values = scores below latent curve)
            if marg:
                s_neg = pm.HalfFlat("s_neg", dims="benchmark")
                pm.Potential("s_prior", pt.sum(hermite_logp(
                    pt.log(s_neg), neg_skew_table(-2 - top_n / 2, 0.5, 1.0))))
                s = pm.Deterministic("s", -s_neg, dims="benchmark")
            else:
                s_mu = pm.Normal(
                    "s_mu", mu=-2 - top_n / 2, sigma=0.5, dims=None if joint else "benchmark"
                )
                s_sigma = pm.HalfNormal(
                    "s_sigma", sigma=1.0, dims=None if joint else "benchmark"
                )
                s = pm.TruncatedNormal("s", mu=s_mu, sigma=s_sigma, upper=0, dims="benchmark")

            SkewNormalTail(
                "y",
                mu=mu,
                sigma=xi,
                alpha=s[idx],
                observed=d["score"].to_numpy(),
                dims="obs",
            )
        else:
            pm.Normal(
                "y",
                mu=mu,
                sigma=xi,
                observed=d["score"].to_numpy(),
                dims="obs",
            )

    return model
