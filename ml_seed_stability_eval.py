# -*- coding: utf-8 -*-
"""
ML Multiple Random Seeds Stability Validation Script
Trains top-N classical ML models across 5 different random seeds to compute
mean +/- std accuracy and F1 score for thesis defense.

Usage:
    python ml_seed_stability_eval.py <RUN_DIR>

Example:
    python ml_seed_stability_eval.py thesis_pipeline/ML/runs/run_2026-08-13_10-50-39
    python ml_seed_stability_eval.py thesis_pipeline/ML/runs/run_2026-08-14_XX-XX-XX

Output files are written INTO the provided RUN_DIR:
    <RUN_DIR>/seed_stability_results_ML.json
    <RUN_DIR>/seed_stability_comparison_ML.png

Notes:
  - MultinomialNB and GaussianNB are fully deterministic (no random_state).
    They will show 0% std across seeds — this is expected and reported as such.
  - VotingClassifier is intentionally excluded: it is a meta-model composed
    of base models already present in the evaluation pool.
  - Hyperparameters are loaded from best_params.json in RUN_DIR to ensure
    consistency with the original Optuna-tuned training run.
"""

import os
import sys
import json
import io
import time
import numpy as np
import scipy.sparse as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# Force UTF-8 encoding for Windows terminal
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
if hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# ── CLI argument — fail loudly if missing ─────────────────────────────────────
if len(sys.argv) < 2:
    print("[ERROR] Usage: python ml_seed_stability_eval.py <RUN_DIR>")
    print("  Example: python ml_seed_stability_eval.py "
          "thesis_pipeline/ML/runs/run_2026-08-13_10-50-39")
    sys.exit(1)

RUN_DIR = sys.argv[1].rstrip("/\\")
if not os.path.isdir(RUN_DIR):
    print(f"[ERROR] RUN_DIR does not exist: '{RUN_DIR}'")
    sys.exit(1)

# Output files go INTO RUN_DIR
OUTPUT_JSON = os.path.join(RUN_DIR, "seed_stability_results_ML.json")
OUTPUT_PLOT = os.path.join(RUN_DIR, "seed_stability_comparison_ML.png")

print(f"[INFO] RUN_DIR  : {RUN_DIR}")
print(f"[INFO] JSON out : {OUTPUT_JSON}")
print(f"[INFO] Plot out : {OUTPUT_PLOT}")


# ── Data loading ───────────────────────────────────────────────────────────────
def load_data():
    """Load train/test splits from RUN_DIR. Supports sparse (.npz) and dense (.npy)."""
    def _load_X(name):
        npz_path = os.path.join(RUN_DIR, f"{name}.npz")
        npy_path  = os.path.join(RUN_DIR, f"{name}.npy")
        if os.path.exists(npz_path):
            return sp.load_npz(npz_path)          # scipy sparse (TF-IDF)
        elif os.path.exists(npy_path):
            return np.load(npy_path)              # dense fallback
        else:
            raise FileNotFoundError(f"Neither {npz_path} nor {npy_path} found.")

    X_train = _load_X("X_train")
    X_test  = _load_X("X_test")
    y_train = np.ravel(np.load(os.path.join(RUN_DIR, "y_train.npy"))).astype(int)
    y_test  = np.ravel(np.load(os.path.join(RUN_DIR, "y_test.npy"))).astype(int)
    return X_train, y_train, X_test, y_test


# ── Model builder — uses best_params.json + random_state ─────────────────────
def build_model(model_key, best_params, seed):
    """
    Instantiate the sklearn model for model_key with Optuna best_params and
    random_state=seed where the model supports it.

    Raises ValueError for unknown model_key — prevents silent wrong-model eval.
    """
    p = best_params.get(model_key, {})

    if model_key == "LogisticRegression":
        return LogisticRegression(
            C=p.get("C", 1.0),
            solver=p.get("solver", "liblinear"),
            max_iter=1000,
            random_state=seed
        )
    elif model_key == "LinearSVC":
        # Wrap in CalibratedClassifierCV for probability output consistency
        base = LinearSVC(C=p.get("C", 1.0), max_iter=2000, random_state=seed)
        return CalibratedClassifierCV(base, cv=3)
    elif model_key == "SGDClassifier":
        return SGDClassifier(
            loss=p.get("loss", "hinge"),
            alpha=p.get("alpha", 0.0001),
            max_iter=1000,
            random_state=seed
        )
    elif model_key == "RandomForestClassifier":
        return RandomForestClassifier(
            n_estimators=p.get("n_estimators", 100),
            max_depth=p.get("max_depth", None),
            min_samples_split=p.get("min_samples_split", 2),
            n_jobs=-1,
            random_state=seed
        )
    elif model_key == "MultinomialNB":
        # Fully deterministic — random_state has no effect, seed ignored
        return MultinomialNB(alpha=p.get("alpha", 1.0))
    elif model_key == "GaussianNB":
        # Fully deterministic — random_state has no effect, seed ignored
        return GaussianNB(var_smoothing=p.get("var_smoothing", 1e-9))
    elif model_key in ("auto_model", "auto_model (HistGradientBoosting)"):
        return HistGradientBoostingClassifier(
            learning_rate=p.get("learning_rate", 0.1),
            max_iter=p.get("max_iter", 100),
            max_depth=p.get("max_depth", None),
            random_state=seed
        )
    else:
        raise ValueError(
            f"[ERROR] Unknown model_key: '{model_key}'. "
            f"Must be one of: LogisticRegression, LinearSVC, SGDClassifier, "
            f"RandomForestClassifier, MultinomialNB, GaussianNB, auto_model"
        )


def is_deterministic(model_key):
    """Return True for models with no random component (std will always be 0)."""
    return model_key in ("MultinomialNB", "GaussianNB")


# Models that cannot handle scipy sparse matrices — must receive dense numpy arrays
DENSE_REQUIRED = {"GaussianNB", "auto_model"}


# ── Dynamic top-N selection from auto_ML_results.json ─────────────────────────
# These are the canonical build_model() keys
SUPPORTED_ML_KEYS = {
    "logisticregression":           "LogisticRegression",
    "linearsvc":                    "LinearSVC",
    "sgdclassifier":                "SGDClassifier",
    "randomforestclassifier":       "RandomForestClassifier",
    "multinomialnb":                "MultinomialNB",
    "gaussiannb":                   "GaussianNB",
    "auto_model":                   "auto_model",
    "histgradientboosting":         "auto_model",
}

# VotingClassifier is deliberately excluded — it is a meta-model composed of
# base models already present in the evaluation pool.
EXCLUDED_KEYS = {"votingclassifier", "voting"}


def select_top_models(run_dir, n=4):
    results_path = os.path.join(run_dir, "auto_ML_results.json")
    if not os.path.exists(results_path):
        raise FileNotFoundError(f"auto_ML_results.json not found in {run_dir}")

    with open(results_path, "r", encoding="utf-8") as f:
        res_dict = json.load(f)

    sorted_models = sorted(
        res_dict.items(),
        key=lambda item: item[1].get("f1_score", item[1].get("accuracy", 0)),
        reverse=True
    )

    selected = []
    for raw_name, _ in sorted_models:
        clean = raw_name.lower().replace("-", "_").replace(" ", "_").replace("(", "").replace(")", "")
        # Skip VotingClassifier
        if any(ex in clean for ex in EXCLUDED_KEYS):
            print(f"[SKIP] '{raw_name}' — VotingClassifier excluded (meta-model)")
            continue
        # Map to canonical key
        matched = None
        for fragment, canonical in SUPPORTED_ML_KEYS.items():
            if fragment in clean and canonical not in selected:
                matched = canonical
                break
        if matched:
            selected.append(matched)
            print(f"[SELECT] '{raw_name}' → '{matched}'")
        if len(selected) == n:
            break

    if len(selected) < 2:
        raise RuntimeError(
            f"Could not resolve at least 2 model names from auto_ML_results.json. "
            f"Found: {selected}. Check SUPPORTED_ML_KEYS."
        )

    print(f"[DYNAMIC SELECTION] Top-{len(selected)} ML models: {selected}")
    return selected


# ── Main evaluation loop ───────────────────────────────────────────────────────
def main():
    print("\n--- Starting Multiple Random Seeds Validation (ML) ---")

    X_train, y_train, X_test, y_test = load_data()
    sparse = sp.issparse(X_train)
    print(f"[INFO] Dataset: Train={X_train.shape}, Test={X_test.shape}, "
          f"sparse={'yes' if sparse else 'no'}")

    # Load best hyperparameters
    params_path = os.path.join(RUN_DIR, "best_params.json")
    if os.path.exists(params_path):
        with open(params_path, "r", encoding="utf-8") as f:
            best_params = json.load(f)
        print(f"[INFO] Loaded best_params.json ({len(best_params)} entries)")
    else:
        best_params = {}
        print("[WARN] best_params.json not found — using sklearn defaults")

    seeds = [0, 42, 100, 555, 2026]
    target_models = select_top_models(RUN_DIR, n=4)

    summary_results = {}

    for model_key in target_models:
        det = is_deterministic(model_key)
        tag = " [deterministic]" if det else ""
        print(f"\n[EVAL] Model '{model_key}'{tag} across {len(seeds)} random seeds...")

        seed_accs, seed_f1s, seed_details = [], [], []
        t0 = time.time()

        # Pre-convert to dense once (outside seed loop) for models that
        # cannot handle scipy sparse — avoids repeating expensive toarray()
        # 5 times for large datasets (e.g. 82K × 10004 features).
        if model_key in DENSE_REQUIRED and sp.issparse(X_train):
            print(f"  [INFO] Converting sparse → dense for {model_key} "
                  f"({X_train.shape[0]}×{X_train.shape[1]}) ...")
            _X_tr = X_train.toarray()
            _X_te = X_test.toarray()
        else:
            _X_tr = X_train
            _X_te = X_test

        for seed in seeds:
            model = build_model(model_key, best_params, seed)

            model.fit(_X_tr, y_train)
            preds = model.predict(_X_te)

            acc = float(accuracy_score(y_test, preds))
            f1  = float(f1_score(y_test, preds, zero_division=0))
            seed_accs.append(acc)
            seed_f1s.append(f1)
            seed_details.append({"seed": seed,
                                  "accuracy": round(acc, 4),
                                  "f1": round(f1, 4)})
            print(f"  -> Seed {seed:4d} | Acc: {acc:.4f} | F1: {f1:.4f}")

        mean_acc = float(np.mean(seed_accs))
        std_acc  = float(np.std(seed_accs))
        mean_f1  = float(np.mean(seed_f1s))
        std_f1   = float(np.std(seed_f1s))
        elapsed  = round(time.time() - t0, 2)

        summary_results[model_key] = {
            "mean_accuracy":       round(mean_acc, 4),
            "std_accuracy":        round(std_acc, 4),
            "formatted_accuracy":  f"{mean_acc*100:.2f}% ± {std_acc*100:.2f}%",
            "mean_f1":             round(mean_f1, 4),
            "std_f1":              round(std_f1, 4),
            "formatted_f1":        f"{mean_f1*100:.2f}% ± {std_f1*100:.2f}%",
            "deterministic":       det,
            "execution_time_seconds": elapsed,
            "seed_runs":           seed_details,
        }
        print(f" ==> {model_key:25s} Mean Acc: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%"
              f" | Mean F1: {mean_f1*100:.2f}% ± {std_f1*100:.2f}%")

    # ── Save JSON ──────────────────────────────────────────────────────────────
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2, ensure_ascii=False)
    print(f"\n[SAVED] JSON → {OUTPUT_JSON}")

    # ── Plot ───────────────────────────────────────────────────────────────────
    colours = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
               '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    model_names = list(summary_results.keys())
    means = [summary_results[m]["mean_accuracy"] for m in model_names]
    stds  = [summary_results[m]["std_accuracy"]  for m in model_names]

    # Determine y-axis range dynamically
    y_min = max(0.0, min(means) - max(stds) - 0.02)
    y_min = max(y_min, 0.90)   # never go below 0.90 for readability

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(model_names, means, yerr=stds, capsize=5,
                  color=colours[:len(model_names)], alpha=0.85)
    ax.set_ylim(y_min, 1.0)
    ax.set_title("ML Model Accuracy Stability Across 5 Random Seeds (Mean ± Std)",
                 fontsize=13, fontweight='bold')
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.5, axis='y')

    for bar, m_name, mean, std in zip(bars, model_names, means, stds):
        det_tag = "*" if summary_results[m_name]["deterministic"] else ""
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.003,
            f"{mean*100:.2f}%{det_tag}\n(±{std*100:.2f}%)",
            ha='center', va='bottom', fontsize=10, fontweight='bold'
        )

    # Add footnote for deterministic models
    det_models = [m for m in model_names if summary_results[m]["deterministic"]]
    if det_models:
        ax.annotate(
            "* Deterministic model — 0% variance is expected by design",
            xy=(0.01, 0.01), xycoords='axes fraction',
            fontsize=8, color='gray'
        )

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=300)
    plt.close()
    print(f"[SAVED] Plot → {OUTPUT_PLOT}")

    print("\n[SUCCESS] ML multiple seed evaluation complete.")


if __name__ == "__main__":
    main()
