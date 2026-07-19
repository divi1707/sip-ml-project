"""
Feature extraction for SIP spectra.

Two tracks:
1. Classical: nonlinear least-squares Cole-Cole curve fitting (scipy).
   This is the traditional industry inversion approach -- slow,
   sensitive to initial guess, and can fail to converge on noisy data.
2. ML-ready: raw amplitude/phase spectrum + simple derived features,
   used directly as ML model input (no inversion needed).
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import sys, os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from data.generate_data import FREQS, OMEGA, cole_cole


def _cc_model_flat(omega, rho0, m, log10_tau, c):
    """Cole-Cole model returning concatenated [amp..., phase...] for curve_fit."""
    tau = 10 ** log10_tau
    rho = cole_cole(rho0, m, tau, c, omega=omega)
    amp = np.abs(rho)
    phase = -np.angle(rho) * 1000
    return np.concatenate([amp, phase])


def fit_cole_cole(amp, phase_mrad, omega=OMEGA):
    """Classical nonlinear inversion. Returns (params, success_flag)."""
    ydata = np.concatenate([amp, phase_mrad])
    p0 = [amp[0], 0.1, 0, 0.3]  # rho0 guess, m, log10(tau), c
    bounds = ([1e-3, 1e-4, -5, 0.05], [1e6, 0.9, 3, 0.95])
    try:
        popt, _ = curve_fit(_cc_model_flat, omega, ydata, p0=p0, bounds=bounds, maxfev=5000)
        return popt, True
    except Exception:
        return np.array([np.nan] * 4), False


def build_ml_features(df):
    """Return X (raw spectral features) for ML models -- no inversion required."""
    amp_cols = [c for c in df.columns if c.startswith("amp_")]
    phase_cols = [c for c in df.columns if c.startswith("phase_")]
    log_amp = np.log10(df[amp_cols].values)
    phase = df[phase_cols].values
    X = np.hstack([log_amp, phase])
    feature_names = [f"log_amp_{i}" for i in range(len(amp_cols))] + \
                     [f"phase_{i}" for i in range(len(phase_cols))]
    return X, feature_names


def run_classical_inversion_benchmark(df, n_samples=200, seed=0):
    """Run classical Cole-Cole fitting on a subset, report accuracy + failure rate."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=min(n_samples, len(df)), replace=False)
    amp_cols = [c for c in df.columns if c.startswith("amp_")]
    phase_cols = [c for c in df.columns if c.startswith("phase_")]

    results = []
    for i in idx:
        row = df.iloc[i]
        amp = row[amp_cols].values.astype(float)
        phase = row[phase_cols].values.astype(float)
        popt, ok = fit_cole_cole(amp, phase)
        results.append({
            "idx": i,
            "converged": ok,
            "rho0_fit": popt[0], "m_fit": popt[1],
            "tau_fit": 10 ** popt[2] if ok else np.nan, "c_fit": popt[3],
            "rho0_true": row["rho0_true"], "m_true": row["m_true"],
            "tau_true": row["tau_true"], "c_true": row["c_true"],
        })
    return pd.DataFrame(results)
