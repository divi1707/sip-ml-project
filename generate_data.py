"""
Synthetic Spectral Induced Polarization (SIP) dataset generator.

Physics:
    Complex resistivity (Cole-Cole model):
        rho*(w) = rho0 * [ 1 - m * (1 - 1 / (1 + (i*w*tau)^c)) ]
    where:
        rho0 : DC resistivity (ohm-m)
        m    : chargeability (0-1)
        tau  : time constant (s)
        c    : Cole-Cole exponent (frequency dependence, 0-1)
        w    : angular frequency = 2*pi*f

Classes (parameter ranges approximate typical mineral-exploration SIP
signatures reported in the literature, e.g. Bérubé et al. 2018 on the
Canadian Malartic gold deposit, and general SIP reviews on sulfide vs.
clay/graphite discrimination):

    0 - barren_host      : low chargeability, high resistivity
    1 - disseminated_sulfide : moderate m, moderate tau
    2 - massive_sulfide   : high m, low resistivity, longer tau
    3 - clay              : moderate-high m, small tau, LOW c (broad relaxation)
                             -> classic false positive for sulfides
    4 - graphite          : very high m, very low c, short tau
                             -> classic false positive for sulfides

This is synthetic, physics-based training data (not measured field data).
It is meant to demonstrate the ML pipeline; before industrial use it must
be calibrated / validated against real lab or field SIP measurements.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

CLASSES = {
    0: "barren_host",
    1: "disseminated_sulfide",
    2: "massive_sulfide",
    3: "clay",
    4: "graphite",
}

# (rho0_range, m_range, log10_tau_range, c_range)
PARAM_RANGES = {
    0: ((500, 5000), (0.005, 0.03), (-2, 1), (0.25, 0.45)),
    1: ((100, 1000), (0.05, 0.15), (-1, 1), (0.30, 0.50)),
    2: ((10, 150), (0.15, 0.45), (0, 2), (0.35, 0.55)),
    3: ((20, 300), (0.08, 0.25), (-3, -1), (0.10, 0.25)),
    4: ((5, 100), (0.30, 0.60), (-2, 0), (0.10, 0.20)),
}

FREQS = np.logspace(-2, 3, 40)  # 0.01 Hz to 1000 Hz, 40 points
OMEGA = 2 * np.pi * FREQS


def cole_cole(rho0, m, tau, c, omega=OMEGA):
    z = (1j * omega * tau) ** c
    rho = rho0 * (1 - m * (1 - 1 / (1 + z)))
    return rho


def sample_params(cls):
    rho0_r, m_r, logtau_r, c_r = PARAM_RANGES[cls]
    rho0 = RNG.uniform(*rho0_r)
    m = RNG.uniform(*m_r)
    tau = 10 ** RNG.uniform(*logtau_r)
    c = RNG.uniform(*c_r)
    return rho0, m, tau, c


def add_noise(rho, noise_level=0.03):
    """Multiplicative Gaussian noise on amplitude, additive small noise on phase."""
    amp = np.abs(rho)
    phase = np.angle(rho)
    amp_noisy = amp * (1 + RNG.normal(0, noise_level, size=amp.shape))
    phase_noisy = phase + RNG.normal(0, noise_level * 0.05, size=phase.shape)
    return amp_noisy * np.exp(1j * phase_noisy)


def generate_dataset(n_per_class=300, noise_level=0.03):
    rows = []
    for cls in CLASSES:
        for _ in range(n_per_class):
            rho0, m, tau, c = sample_params(cls)
            rho_clean = cole_cole(rho0, m, tau, c)
            rho_noisy = add_noise(rho_clean, noise_level)
            amp = np.abs(rho_noisy)
            phase_mrad = -np.angle(rho_noisy) * 1000  # milliradians, positive convention

            row = {
                "class": cls,
                "class_name": CLASSES[cls],
                "rho0_true": rho0,
                "m_true": m,
                "tau_true": tau,
                "c_true": c,
            }
            for i, f in enumerate(FREQS):
                row[f"amp_{i}"] = amp[i]
                row[f"phase_{i}"] = phase_mrad[i]
            rows.append(row)

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_dataset(n_per_class=300)
    import os
    os.makedirs(os.path.dirname(__file__), exist_ok=True)
    out_path = os.path.join(os.path.dirname(__file__), "synthetic_sip_data.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} synthetic SIP spectra -> {out_path}")
    print(df["class_name"].value_counts())
