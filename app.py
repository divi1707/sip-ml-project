"""
Streamlit demo: ML-based mineral discrimination and Cole-Cole parameter
estimation from Spectral Induced Polarization (SIP) spectra.

Run with:
    streamlit run app.py
"""
import sys, os
sys.path.append(os.path.dirname(__file__))

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib.pyplot as plt

from generate_data import FREQS, CLASSES, cole_cole, sample_params, add_noise
from features import build_ml_features

OUT = "outputs"

st.set_page_config(page_title="SIP Mineral Discrimination", layout="wide")
st.title("ML-Based Mineral Discrimination from Spectral IP")
st.caption(
    "Classifies rock/mineralization type and estimates Cole-Cole parameters "
    "from spectral induced polarization (SIP) data — targeting the sulfide vs. "
    "clay/graphite false-positive problem in mineral exploration."
)

with st.expander("About this project", expanded=False):
    st.markdown(
        """
        **Problem:** In mineral exploration, induced polarization surveys flag
        chargeable subsurface zones as potential sulfide mineralization — but
        clay and graphite produce similarly strong IP responses, causing costly
        false-positive drill targets.

        **Approach:** A random forest classifier trained on synthetic SIP
        spectra (frequency-domain amplitude + phase, generated from the
        Cole-Cole model across published parameter ranges) discriminates
        barren host rock, disseminated sulfide, massive sulfide, clay, and
        graphite. A companion regressor estimates Cole-Cole parameters
        (chargeability *m*, time constant *tau*, exponent *c*) directly from
        the spectrum, without nonlinear curve fitting.

        **Note:** Trained on synthetic, physics-based data — a real deployment
        needs calibration against lab/field SIP measurements.
        """
    )

@st.cache_resource
def load_models():
    model_files = ["classifier_model.joblib", "regressor_model.joblib", "scaler.joblib"]
    missing = [f for f in model_files if not os.path.exists(f"{OUT}/{f}")]
    if missing:
        with st.spinner("First launch: training models (takes ~30-60s)..."):
            data_path = "synthetic_sip_data.csv"
            if not os.path.exists(data_path):
                from generate_data import generate_dataset
                generate_dataset(n_per_class=300).to_csv(data_path, index=False)
            from train_models import main as train_main
            train_main()
    clf = joblib.load(f"{OUT}/classifier_model.joblib")
    reg = joblib.load(f"{OUT}/regressor_model.joblib")
    scaler = joblib.load(f"{OUT}/scaler.joblib")
    return clf, reg, scaler

clf, reg, scaler = load_models()

st.sidebar.header("Generate a test spectrum")
cls_choice = st.sidebar.selectbox(
    "True rock/mineralization type",
    options=list(CLASSES.values()),
    index=1,
)
cls_id = [k for k, v in CLASSES.items() if v == cls_choice][0]
noise = st.sidebar.slider("Noise level", 0.0, 0.15, 0.03, 0.01)
seed = st.sidebar.number_input("Random seed", value=1, step=1)

if st.sidebar.button("Generate & Predict"):
    rng_state = np.random.default_rng(int(seed))
    import generate_data as gd
    gd.RNG = rng_state
    rho0, m, tau, c = sample_params(cls_id)
    rho_clean = cole_cole(rho0, m, tau, c)
    rho_noisy = add_noise(rho_clean, noise)
    amp = np.abs(rho_noisy)
    phase = -np.angle(rho_noisy) * 1000

    row = {"class": cls_id}
    for i in range(len(FREQS)):
        row[f"amp_{i}"] = amp[i]
        row[f"phase_{i}"] = phase[i]
    df_row = pd.DataFrame([row])
    X, _ = build_ml_features(df_row)
    X_s = scaler.transform(X)

    pred_class = clf.predict(X_s)[0]
    pred_proba = clf.predict_proba(X_s)[0]
    pred_params = reg.predict(X_s)[0]

    col1, col2 = st.columns(2)
    with col1:
        fig, axes = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
        axes[0].loglog(FREQS, amp, "o-")
        axes[0].set_ylabel("Amplitude (ohm-m)")
        axes[1].semilogx(FREQS, phase, "o-", color="darkorange")
        axes[1].set_ylabel("Phase (mrad)")
        axes[1].set_xlabel("Frequency (Hz)")
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.subheader("Prediction")
        st.metric("True class", cls_choice)
        st.metric("Predicted class", CLASSES[pred_class],
                   delta="correct" if pred_class == cls_id else "MISCLASSIFIED")
        proba_df = pd.DataFrame({"class": list(CLASSES.values()), "probability": pred_proba})
        st.bar_chart(proba_df.set_index("class"))

        st.subheader("Cole-Cole parameters (ML-estimated vs. true)")
        est_m, est_logtau, est_c = pred_params
        results = pd.DataFrame({
            "parameter": ["m (chargeability)", "tau (s)", "c (exponent)"],
            "true": [m, tau, c],
            "ML estimate": [est_m, 10 ** est_logtau, est_c],
        })
        st.dataframe(results, hide_index=True)
else:
    st.info("Set options in the sidebar and click **Generate & Predict**.")

st.divider()
st.subheader("Model performance (held-out test set)")
c1, c2 = st.columns(2)
with c1:
    st.image(f"{OUT}/confusion_matrix.png", caption="Classification confusion matrix")
with c2:
    st.image(f"{OUT}/feature_importance.png", caption="Top spectral features driving classification")
