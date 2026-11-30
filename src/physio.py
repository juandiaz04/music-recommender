"""Physiological module: resting-HR sampling, HRR zones and the first-order HR generator.

Replaces two things from the original pipeline:

* the i.i.d. beta sampler, by an ODE-driven generator with real temporal structure;
* %HRmax zone normalisation, by %HRR (Karvonen).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- zones
# ACSM intensity bands. The %HRmax column is kept only to quantify the difference.
ZONE_NAMES = ["very light", "light", "moderate", "vigorous", "near maximal"]
BANDS_HRMAX = [(0.00, 0.57), (0.57, 0.64), (0.64, 0.77), (0.77, 0.96), (0.96, 9.0)]
BANDS_HRR = [(0.00, 0.30), (0.30, 0.40), (0.40, 0.60), (0.60, 0.90), (0.90, 9.0)]


def zone_index(fraction: float, bands=BANDS_HRR) -> int:
    for i, (lo, hi) in enumerate(bands):
        if lo <= fraction < hi:
            return i
    return len(bands) - 1


def hrr_fraction(hr, hr_rest, hr_max):
    """Karvonen: fraction of heart-rate reserve. Affine, with the correct intercept."""
    return (np.asarray(hr, float) - hr_rest) / (hr_max - hr_rest)


def hrmax_fraction(hr, hr_max):
    """Legacy normalisation. Linear through the origin, which is physiologically wrong."""
    return np.asarray(hr, float) / hr_max


def tanaka_hr_max(age):
    """Age-predicted maximal HR (Tanaka, Monahan & Seals, 2001). Residual SD ~7-11 bpm."""
    return 208.0 - 0.7 * np.asarray(age, float)


# ------------------------------------------------------------------- resting HR
class RestingHRModel:
    """Resting-HR distribution estimated from real data instead of a fixed default.

    The original pipeline left resting HR at a constant (60 bpm for every user in the
    converted FitRec file), which destroys a source of real between-subject variation:
    the reserve ratio r = HR_rest / HR_max determines on which side of the %HRmax bias
    a subject falls, and a constant collapses the whole cohort onto one side.

    Estimator: per-user minimum of the per-session minimum HR, across their history.
    This is an *upper bound* on true resting HR -- sessions rarely start at true rest --
    with a bias of a few bpm. Two alternatives were tested and rejected:

    * the recovery asymptote of the first-order ODE, fitted on cool-downs. Measured on
      2,311 FitRec sessions it returns a median of 112 bpm, +45 above this estimator,
      because HR does not return to rest within a session: the fit converges on the
      post-exercise plateau, not on rest.
    * a literature-based population distribution, which carries no per-user information.

    The reserve RATIO is sampled rather than resting HR on its own, so that the implied
    reserve is always physiological.
    """

    def __init__(self, ratios: np.ndarray, hr_rest_values: np.ndarray):
        self.ratios = np.asarray(ratios, float)
        self.values = np.asarray(hr_rest_values, float)

    @classmethod
    def from_session_meta(cls, meta: pd.DataFrame, min_sessions: int = 3):
        """Fit from a per-session metadata table with user_id, hr_min and hr_max_user."""
        g = meta.groupby("user_id").agg(n=("hr_min", "size"), rest=("hr_min", "min"))
        g = g[g.n >= min_sessions]
        hm = meta.dropna(subset=["hr_max_user"]).drop_duplicates("user_id")
        hm = hm.set_index("user_id")["hr_max_user"]
        j = g.join(hm).dropna()
        j = j[(j.rest > 30) & (j.rest < 120) & (j.hr_max_user - j.rest > 60)]
        return cls((j.rest / j.hr_max_user).values, j.rest.values)

    def sample(self, hr_max, rng: np.random.Generator):
        """Draw a resting HR consistent with the given maximal HR."""
        hr_max = np.asarray(hr_max, float)
        r = rng.choice(self.ratios, size=hr_max.shape if hr_max.ndim else None)
        return np.clip(r * hr_max, 35.0, 110.0)

    def describe(self) -> dict:
        q = np.percentile(self.values, [10, 50, 90])
        rq = np.percentile(self.ratios, [10, 50, 90])
        return dict(n_users=len(self.values),
                    hr_rest_p10=q[0], hr_rest_median=q[1], hr_rest_p90=q[2],
                    ratio_p10=rq[0], ratio_median=rq[1], ratio_p90=rq[2])


# ------------------------------------------------------------------ HR generator
def intensity_profile(n_min, x_mean, kind="continuous", sigma_x=0.05, phi=0.75,
                      rng: np.random.Generator | None = None):
    """Intensity in fraction of reserve: session shape plus an AR(1) fluctuation.

    The AR(1) term is what gives the generated HR a realistic autocorrelation and
    |delta 60s|; without it the ODE output is far too smooth.
    """
    rng = rng or np.random.default_rng()
    wu, cd = max(3, n_min // 10), max(3, n_min // 12)
    shape = np.ones(n_min)
    shape[:wu] = np.linspace(0.45, 1.0, wu)
    shape[-cd:] = np.linspace(1.0, 0.55, cd)
    if kind == "intervals":
        block = max(2, n_min // 8)
        for i in range(wu, n_min - cd, 2 * block):
            shape[i:i + block] *= 1.18
            shape[i + block:i + 2 * block] *= 0.80
    e = np.zeros(n_min)
    for i in range(1, n_min):
        e[i] = phi * e[i - 1] + rng.normal(0.0, sigma_x)
    x = shape * x_mean + e
    x *= x_mean / max(x.mean(), 1e-9)          # honour the requested mean intensity
    return np.clip(x, 0.05, 1.15)


# Calibrated against FitRec (6,232 real sessions, 352 users): sigma_x and meas_noise
# were fitted on TRAINING users to match the median autocorrelation and |delta 60s| of
# real traces; tau_log_mu / tau_log_sd come from the ARX fits after deconvolving the
# estimation error (34 % of the observed variance in log tau was measurement noise).
#
# KNOWN GAP: the calibration grid hit its boundary at meas_noise = 6, and the resulting
# autocorrelation (0.81) is still above the real target (0.66). Widening the grid is
# pending; see reports/ for the current mismatch.
CALIB = dict(sigma_x=0.02, phi=0.75, meas_noise=6.0, tau_log_mu=4.95, tau_log_sd=0.50)


def generate_hr(hr_rest, hr_max, hr_mean, n_min, tau=None, kind="continuous",
                sigma_x=CALIB["sigma_x"], phi=CALIB["phi"],
                meas_noise=CALIB["meas_noise"], tau_log_mu=CALIB["tau_log_mu"],
                tau_log_sd=CALIB["tau_log_sd"], rng: np.random.Generator | None = None):
    """Generate one HR series with a first-order ODE driven by an intensity profile.

        HR_{k+1} = a HR_k + (1-a) * (HR_rest + x_k * reserve),   a = exp(-dt/tau)

    The gain is the MEASURED reserve, so no gain parameter has to be estimated: the
    input is already expressed in heart-rate units. tau is sampled from a lognormal
    whose spread has been deconvolved of estimation error.

    `hr_mean` is required and cannot be derived from hr_rest and hr_max: a generator
    SPECIFIES the intensity, it does not infer it.
    """
    rng = rng or np.random.default_rng()
    if not (hr_rest < hr_mean < hr_max):
        raise ValueError(f"need hr_rest < hr_mean < hr_max, got {hr_rest}/{hr_mean}/{hr_max}")
    if tau is None:
        tau = float(np.exp(rng.normal(tau_log_mu, tau_log_sd)))
    reserve = hr_max - hr_rest
    x_mean = (hr_mean - hr_rest) / reserve      # unit DC gain -> mean is honoured exactly
    x = intensity_profile(n_min, x_mean, kind, sigma_x, phi, rng)
    a = np.exp(-60.0 / tau)                     # one-minute step
    hr = np.empty(n_min)
    hr[0] = hr_rest + 0.45 * reserve * x[0]
    for i in range(n_min - 1):
        hr[i + 1] = a * hr[i] + (1 - a) * (hr_rest + x[i] * reserve)
    hr = hr + rng.normal(0.0, meas_noise, n_min)
    return hr, x, tau


def series_stats(x) -> dict:
    """Metrics used to compare generated and real cohorts."""
    x = np.asarray(x, float)
    d = np.diff(x)
    return dict(hr_mean=float(np.mean(x)), hr_sd=float(np.std(x, ddof=1)),
                acf1=float(np.corrcoef(x[:-1], x[1:])[0, 1]),
                delta_sd=float(np.std(d, ddof=1)),
                delta_abs=float(np.mean(np.abs(d))))
