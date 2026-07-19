"""
Train and evaluate:
  1. Classifier: rock/mineralization type from raw SIP spectrum
     (sulfide vs. clay/graphite vs. barren -- the industry false-positive problem)
  2. Regressor: Cole-Cole parameters (m, tau, c) directly from spectrum via ML
     (compared against classical nonlinear curve-fit inversion)
"""
import sys, os, time
sys.path.append(os.path.dirname(__file__))

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, r2_score, mean_absolute_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generate_data import CLASSES
from features import build_ml_features, run_classical_inversion_benchmark

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)


def main():
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "synthetic_sip_data.csv"))
    X, feat_names = build_ml_features(df)
    y_class = df["class"].values
    y_params = df[["m_true", "tau_true", "c_true"]].copy()
    y_params["log_tau_true"] = np.log10(y_params["tau_true"])
    y_params = y_params[["m_true", "log_tau_true", "c_true"]].values

    X_train, X_test, yc_train, yc_test, yp_train, yp_test, idx_train, idx_test = train_test_split(
        X, y_class, y_params, np.arange(len(df)), test_size=0.25, random_state=42, stratify=y_class
    )

    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    # ---------------- 1. Classification ----------------
    clf = RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1)
    clf.fit(X_train_s, yc_train)
    yc_pred = clf.predict(X_test_s)

    class_names = [CLASSES[i] for i in sorted(CLASSES)]
    report = classification_report(yc_test, yc_pred, target_names=class_names)
    cm = confusion_matrix(yc_test, yc_pred)

    print("=== Classification report (rock/mineralization type) ===")
    print(report)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names))); ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names))); ax.set_yticklabels(class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix - Mineralization Classification")
    plt.tight_layout()
    plt.savefig(f"{OUT}/confusion_matrix.png", dpi=150)
    plt.close()

    # Focused industry metric: sulfide vs clay/graphite confusion (false positive rate)
    sulfide_ids = {1, 2}
    lookalike_ids = {3, 4}
    fp = sum((yc_pred[i] in sulfide_ids and yc_test[i] in lookalike_ids) for i in range(len(yc_test)))
    n_lookalike = sum(yc_test[i] in lookalike_ids for i in range(len(yc_test)))
    fp_rate = fp / n_lookalike if n_lookalike else 0.0
    print(f"Clay/graphite misclassified as sulfide (false positive) rate: {fp_rate:.2%}")

    # ---------------- 2. ML parameter regression ----------------
    reg = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    reg.fit(X_train_s, yp_train)
    yp_pred = reg.predict(X_test_s)

    param_names = ["m", "log_tau", "c"]
    print("\n=== ML Cole-Cole parameter estimation (test set) ===")
    ml_metrics = {}
    for i, name in enumerate(param_names):
        r2 = r2_score(yp_test[:, i], yp_pred[:, i])
        mae = mean_absolute_error(yp_test[:, i], yp_pred[:, i])
        ml_metrics[name] = {"r2": r2, "mae": mae}
        print(f"  {name}: R2={r2:.3f}  MAE={mae:.4f}")

    # ---------------- 3. Classical inversion benchmark (speed + robustness) ----------------
    print("\n=== Classical Cole-Cole curve-fit inversion benchmark (200 samples) ===")
    t0 = time.time()
    classical_df = run_classical_inversion_benchmark(df, n_samples=200, seed=1)
    classical_time = time.time() - t0
    conv_rate = classical_df["converged"].mean()
    print(f"Convergence rate: {conv_rate:.1%}  |  Time for 200 spectra: {classical_time:.2f}s "
          f"({classical_time/200*1000:.1f} ms/spectrum)")

    t0 = time.time()
    _ = reg.predict(X_test_s[:200])
    ml_time = time.time() - t0
    print(f"ML regressor time for 200 spectra: {ml_time:.4f}s ({ml_time/200*1000:.3f} ms/spectrum)")

    conv = classical_df[classical_df["converged"]]
    m_r2_classical = r2_score(conv["m_true"], conv["m_fit"]) if len(conv) > 1 else np.nan
    print(f"Classical inversion m R2 (converged subset only): {m_r2_classical:.3f}")

    # ---------------- Save everything ----------------
    joblib.dump(clf, f"{OUT}/classifier_model.joblib")
    joblib.dump(reg, f"{OUT}/regressor_model.joblib")
    joblib.dump(scaler, f"{OUT}/scaler.joblib")

    with open(f"{OUT}/results_summary.txt", "w") as f:
        f.write("=== Classification report ===\n")
        f.write(report + "\n")
        f.write(f"Clay/graphite -> sulfide false positive rate: {fp_rate:.2%}\n\n")
        f.write("=== ML parameter estimation ===\n")
        for name, m in ml_metrics.items():
            f.write(f"{name}: R2={m['r2']:.3f} MAE={m['mae']:.4f}\n")
        f.write(f"\n=== Classical inversion ===\n")
        f.write(f"Convergence rate: {conv_rate:.1%}\n")
        f.write(f"Classical time/spectrum: {classical_time/200*1000:.1f} ms\n")
        f.write(f"ML time/spectrum: {ml_time/200*1000:.3f} ms\n")
        f.write(f"Classical m R2 (converged only): {m_r2_classical:.3f}\n")
        f.write(f"ML m R2 (full test set, incl. hard cases): {ml_metrics['m']['r2']:.3f}\n")

    # Feature importance plot
    importances = clf.feature_importances_
    top_idx = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(range(len(top_idx)), importances[top_idx])
    ax.set_yticks(range(len(top_idx)))
    ax.set_yticklabels([feat_names[i] for i in top_idx])
    ax.set_xlabel("Feature importance")
    ax.set_title("Top 15 spectral features (classification)")
    plt.tight_layout()
    plt.savefig(f"{OUT}/feature_importance.png", dpi=150)
    plt.close()

    print(f"\nSaved models, metrics, and plots to {OUT}/")
    return {
        "fp_rate": fp_rate, "ml_metrics": ml_metrics, "conv_rate": conv_rate,
        "classical_time": classical_time, "ml_time": ml_time, "m_r2_classical": m_r2_classical,
    }


if __name__ == "__main__":
    main()
