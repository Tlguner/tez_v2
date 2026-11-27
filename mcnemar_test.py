# -*- coding: utf-8 -*-
"""
Universal McNemar Statistical Significance Test Script
Dynamically compares test predictions of top models (DL vs DL, ML vs ML, DL vs ML)
across any dataset (18.6K, 82.5K, etc.) using continuity-corrected McNemar's test.

Updates:
- Uses verified PyTorch forward fallback to load all 9 DL architectures accurately.
- Saves every evaluated model's binary test predictions (y_pred) to
  <run_dir>/predictions/<model_name>_y_pred.npy for full reproducibility.
- Automatically preserves any pre-existing mcnemar_test_results.json as
  mcnemar_test_results_old.json before writing updated results.
"""

import os
import sys
import glob
import json
import io
import shutil
import torch
import torch.nn as nn
import numpy as np
import joblib
from scipy.stats import chi2

# Force UTF-8 encoding for Windows terminal
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
if hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

try:
    from auto_DL_models import *
except Exception as e:
    print(f"[WARN] Could not import auto_DL_models: {e}")


# Canonical counterpart mapping for strict paired ML vs DL testing
CANONICAL_COUNTERPARTS = {
    "run_2026-08-19_14-03-50": os.path.join(REPO_DIR, "thesis_pipeline", "ML", "runs", "run_2026-08-13_16-34-25"),
    "run_2026-08-19_13-34-57": os.path.join(REPO_DIR, "thesis_pipeline", "ML", "runs", "run_2026-08-13_10-50-39"),
    "run_2026-08-13_16-34-25": os.path.join(REPO_DIR, "thesis_pipeline", "DL", "runs", "run_2026-08-19_14-03-50"),
    "run_2026-08-13_10-50-39": os.path.join(REPO_DIR, "thesis_pipeline", "DL", "runs", "run_2026-08-19_13-34-57"),
}


def find_latest_run(mode="DL"):
    runs_dir = os.path.join(REPO_DIR, "thesis_pipeline", mode, "runs")
    if os.path.exists(runs_dir):
        valid = [
            r for r in glob.glob(os.path.join(runs_dir, "run_*"))
            if os.path.exists(os.path.join(r, "models"))
            and os.path.exists(os.path.join(r, "auto_ML_results.json"))
        ]
        valid.sort(key=lambda x: os.path.basename(x).replace("-", "").replace("_", ""))
        if valid:
            return valid[-1]
    latest = os.path.join(REPO_DIR, "thesis_pipeline", mode, "latest")
    if os.path.exists(latest):
        return latest
    return None


def load_dataset_from_run(run_dir):
    """Loads X_test and y_test from a run directory (supports both .npy and .npz)."""
    x_npy = os.path.join(run_dir, "X_test.npy")
    y_npy = os.path.join(run_dir, "y_test.npy")

    if os.path.exists(x_npy) and os.path.exists(y_npy):
        X_test = np.load(x_npy)
        y_test = np.ravel(np.load(y_npy)).astype(int)
        return X_test, y_test

    x_npz = os.path.join(run_dir, "X_test.npz")
    if os.path.exists(x_npz) and os.path.exists(y_npy):
        import scipy.sparse
        X_test = scipy.sparse.load_npz(x_npz)
        y_test = np.ravel(np.load(y_npy)).astype(int)
        return X_test, y_test

    return None, None


def forward_pytorch(m, bx):
    """Safely executes forward pass on saved PyTorch models with legacy architecture fallback."""
    try:
        return m(bx)
    except Exception:
        if hasattr(m, 'conv3') and hasattr(m, 'conv4') and hasattr(m, 'conv5'):
            emb = m.embedding(bx).transpose(1, 2)
            c3 = m.pool(torch.relu(m.conv3(emb))).squeeze(-1)
            c4 = m.pool(torch.relu(m.conv4(emb))).squeeze(-1)
            c5 = m.pool(torch.relu(m.conv5(emb))).squeeze(-1)
            cat = torch.cat([c3, c4, c5], dim=1)
            return m.sigmoid(m.fc(m.dropout(cat)))
        elif hasattr(m, 'attn'):
            x = m.embedding(bx)
            gru_out, _ = m.gru(x)
            attn_out, _ = m.attn(gru_out, gru_out, gru_out)
            attn_out = attn_out.transpose(1, 2)
            p_layer = m.pool if hasattr(m, 'pool') else getattr(m, 'adaptive_pool', None)
            if p_layer is None:
                p_layer = nn.AdaptiveMaxPool1d(1)
            pooled = p_layer(attn_out).squeeze(-1)
            dense = m.relu(m.fc1(pooled))
            dense = m.dropout(dense)
            return m.sigmoid(m.fc2(dense))
        elif hasattr(m, 'conv') and hasattr(m, 'lstm') and not hasattr(m, 'conv3'):
            x = torch.relu(m.conv(m.embedding(bx).transpose(1, 2)))
            p_layer = m.pool if hasattr(m, 'pool') else getattr(m, 'maxpool', None)
            p = p_layer(x).transpose(1, 2)
            out, (hn, cn) = m.lstm(p)
            return m.sigmoid(m.fc(m.dropout(hn[-1])))
        raise


def get_predictions_for_model(model_path, X_test):
    """Universal predictor supporting Scikit-learn and PyTorch models."""
    if not os.path.exists(model_path):
        return None

    # 1. Scikit-learn (.pkl / .joblib)
    if model_path.endswith(".pkl") or model_path.endswith(".joblib"):
        try:
            model = joblib.load(model_path)
            if hasattr(X_test, "toarray") and type(model).__name__ in ["GaussianNB", "HistGradientBoostingClassifier"]:
                return np.ravel(model.predict(X_test.toarray())).astype(int)
            return np.ravel(model.predict(X_test)).astype(int)
        except Exception as e:
            print(f"  [WARN] Failed to load/predict sklearn model {os.path.basename(model_path)}: {e}")
            return None

    # 2. PyTorch (.pt / .h5)
    try:
        model = torch.load(model_path, map_location=device, weights_only=False)
        if isinstance(model, nn.Module) or hasattr(model, "eval"):
            model.to(device)
            model.eval()
            if not hasattr(model, 'pool'):
                model.pool = nn.AdaptiveMaxPool1d(1)
            if not hasattr(model, 'relu'):
                model.relu = nn.ReLU()
            X_tensor = (
                torch.tensor(X_test, dtype=torch.long)
                if isinstance(X_test, np.ndarray)
                else torch.tensor(X_test.toarray(), dtype=torch.long)
            )
            all_probs = []
            with torch.no_grad():
                for i in range(0, len(X_tensor), 512):
                    batch_x = X_tensor[i:i + 512].to(device)
                    outputs = forward_pytorch(model, batch_x)
                    if outputs.shape[-1] == 1:
                        probs = outputs.squeeze(-1)
                    else:
                        probs = torch.softmax(outputs, dim=-1)[:, 1]
                    all_probs.append(probs.cpu().numpy())
            proba = np.concatenate(all_probs).ravel()
            return (proba >= 0.5).astype(int)
    except Exception as e:
        print(f"  [WARN] Failed to load/predict PyTorch model {os.path.basename(model_path)}: {e}")

    return None


def run_mcnemar(preds_A, preds_B, y_true, name_A, name_B):
    """Calculates contingency matrix and continuity-corrected McNemar Chi-Square p-value."""
    if len(preds_A) != len(preds_B) or len(preds_A) != len(y_true):
        return None

    correct_A = (preds_A == y_true)
    correct_B = (preds_B == y_true)

    a = int(np.sum(correct_A & correct_B))
    b = int(np.sum(correct_A & (~correct_B)))
    c = int(np.sum((~correct_A) & correct_B))
    d = int(np.sum((~correct_A) & (~correct_B)))

    if (b + c) > 0:
        stat = float(((abs(b - c) - 1) ** 2) / (b + c))
        p_val = float(chi2.sf(stat, df=1))
    else:
        stat = 0.0
        p_val = 1.0

    significant = bool(p_val < 0.05)

    return {
        "pair": f"{name_A} vs {name_B}",
        "accuracy_A": round(float(np.mean(correct_A)), 4),
        "accuracy_B": round(float(np.mean(correct_B)), 4),
        "contingency_matrix": {"a": a, "b": b, "c": c, "d": d},
        "statistic": round(stat, 4),
        "p_value": p_val,
        "p_value_formatted": f"{p_val:.4e}" if p_val < 0.0001 else f"{p_val:.4f}",
        "significant_at_005": significant,
        "conclusion": (
            "Statistically significant difference detected (p < 0.05)"
            if significant
            else "No statistically significant difference detected (p >= 0.05)"
        ),
    }


def backup_if_needed(json_path):
    """Preserves pre-existing JSON as *_old.json without overwriting existing backups."""
    if os.path.exists(json_path):
        bak_path = json_path.replace(".json", "_old.json")
        if not os.path.exists(bak_path):
            shutil.copy2(json_path, bak_path)
            print(f"[BACKUP] Saved previous JSON to {bak_path}")


def main():
    target_run_dir = sys.argv[1] if len(sys.argv) > 1 else None

    if not target_run_dir or not os.path.exists(target_run_dir):
        target_run_dir = find_latest_run("DL") or find_latest_run("ML")

    if not target_run_dir or not os.path.exists(target_run_dir):
        print("[ERROR] No valid run directory found.")
        return

    target_run_dir = os.path.abspath(target_run_dir)
    print(f"\n--- Universal McNemar Significance Testing ---")
    print(f"Target Run Directory: {target_run_dir}")

    X_test, y_test = load_dataset_from_run(target_run_dir)
    if X_test is None or y_test is None:
        print("[ERROR] Could not load test dataset from run directory.")
        return

    print(f"Loaded Test Samples: {len(y_test)}")

    models_dir = os.path.join(target_run_dir, "models")
    if not os.path.exists(models_dir):
        print(f"[ERROR] Models directory not found: {models_dir}")
        return

    preds_dir = os.path.join(target_run_dir, "predictions")
    os.makedirs(preds_dir, exist_ok=True)

    # Evaluate and save predictions (.npy) for all available models in this run
    model_files = sorted(
        f for f in os.listdir(models_dir)
        if f.endswith(('.pt', '.h5', '.pkl', '.joblib'))
    )
    model_predictions = {}

    for mf in model_files:
        mname = os.path.splitext(mf)[0]
        mpath = os.path.join(models_dir, mf)
        preds = get_predictions_for_model(mpath, X_test)
        if preds is not None:
            model_predictions[mname] = preds
            pred_save_path = os.path.join(preds_dir, f"{mname}_y_pred.npy")
            np.save(pred_save_path, preds)
            acc = float(np.mean(preds == y_test))
            print(f"  -> Model '{mname:22s}' | Acc: {acc*100:.2f}% | Saved: predictions/{mname}_y_pred.npy")

    if len(model_predictions) < 2:
        print("[WARN] Need at least 2 models to perform McNemar comparisons.")
        return

    # Sort models by accuracy descending (tie-breaker: name for determinism)
    sorted_models = sorted(
        model_predictions.keys(),
        key=lambda k: (float(np.mean(model_predictions[k] == y_test)), k),
        reverse=True,
    )
    best_model_name = sorted_models[0]
    print(f"\nChampion Model: {best_model_name} ({np.mean(model_predictions[best_model_name] == y_test)*100:.2f}%)")

    tests_summary = []
    tested_pairs = set()

    # 1. Compare Champion vs all other models in the same run
    for other_name in sorted_models[1:]:
        t = run_mcnemar(
            model_predictions[best_model_name],
            model_predictions[other_name],
            y_test,
            best_model_name,
            other_name,
        )
        if t:
            tests_summary.append(t)
            tested_pairs.add((best_model_name, other_name))
            print(f"\n[TEST] {t['pair']}")
            print(f"  -> a={t['contingency_matrix']['a']}, b={t['contingency_matrix']['b']}, c={t['contingency_matrix']['c']}, d={t['contingency_matrix']['d']}")
            print(f"  -> chi2={t['statistic']} | p={t['p_value_formatted']} | {t['conclusion']}")

    # Explicitly include text_cnn vs bilstm if both exist and were not yet paired
    if "text_cnn" in model_predictions and "bilstm" in model_predictions:
        if ("text_cnn", "bilstm") not in tested_pairs and ("bilstm", "text_cnn") not in tested_pairs:
            t_tb = run_mcnemar(
                model_predictions["text_cnn"],
                model_predictions["bilstm"],
                y_test,
                "text_cnn",
                "bilstm",
            )
            if t_tb:
                tests_summary.append(t_tb)
                print(f"\n[TEST] {t_tb['pair']}")
                print(f"  -> a={t_tb['contingency_matrix']['a']}, b={t_tb['contingency_matrix']['b']}, c={t_tb['contingency_matrix']['c']}, d={t_tb['contingency_matrix']['d']}")
                print(f"  -> chi2={t_tb['statistic']} | p={t_tb['p_value_formatted']} | {t_tb['conclusion']}")

    # 2. Cross-mode comparison against the counterpart canonical run's champion
    is_dl = f"{os.sep}DL{os.sep}" in target_run_dir
    counterpart_mode = "ML" if is_dl else "DL"
    run_basename = os.path.basename(target_run_dir)

    counterpart_run = CANONICAL_COUNTERPARTS.get(run_basename)
    if counterpart_run and os.path.exists(counterpart_run):
        cX_test, cy_test = load_dataset_from_run(counterpart_run)
        if cy_test is not None and np.array_equal(cy_test, y_test):
            c_models_dir = os.path.join(counterpart_run, "models")
            c_preds_dir = os.path.join(counterpart_run, "predictions")
            c_model_files = sorted(
                f for f in os.listdir(c_models_dir)
                if f.endswith(('.pt', '.h5', '.pkl', '.joblib'))
            )
            c_best_name = None
            c_best_preds = None
            c_best_acc = -1.0

            for cmf in c_model_files:
                cmname = os.path.splitext(cmf)[0]
                cached_pred = os.path.join(c_preds_dir, f"{cmname}_y_pred.npy")
                if os.path.exists(cached_pred):
                    cpreds = np.load(cached_pred)
                else:
                    cpreds = get_predictions_for_model(os.path.join(c_models_dir, cmf), cX_test)
                if cpreds is not None and len(cpreds) == len(y_test):
                    cacc = float(np.mean(cpreds == y_test))
                    if cacc > c_best_acc:
                        c_best_acc = cacc
                        c_best_name = cmname
                        c_best_preds = cpreds

            if c_best_preds is not None:
                t_cross = run_mcnemar(
                    model_predictions[best_model_name],
                    c_best_preds,
                    y_test,
                    f"{best_model_name} ({'DL' if is_dl else 'ML'})",
                    f"{c_best_name} ({counterpart_mode})",
                )
                if t_cross:
                    tests_summary.append(t_cross)
                    print(f"\n[CROSS-MODE TEST] {t_cross['pair']}")
                    print(f"  -> a={t_cross['contingency_matrix']['a']}, b={t_cross['contingency_matrix']['b']}, c={t_cross['contingency_matrix']['c']}, d={t_cross['contingency_matrix']['d']}")
                    print(f"  -> chi2={t_cross['statistic']} | p={t_cross['p_value_formatted']} | {t_cross['conclusion']}")

    # Save results to target run directory (and preserve backup if needed)
    run_json = os.path.join(target_run_dir, "mcnemar_test_results.json")
    backup_if_needed(run_json)
    with open(run_json, "w", encoding="utf-8") as f:
        json.dump(tests_summary, f, indent=2, ensure_ascii=False)

    plots_dir = os.path.join(REPO_DIR, "thesis_pipeline", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    plots_json = os.path.join(plots_dir, "mcnemar_test_results.json")
    backup_if_needed(plots_json)
    with open(plots_json, "w", encoding="utf-8") as f:
        json.dump(tests_summary, f, indent=2, ensure_ascii=False)

    print(f"\n[SUCCESS] McNemar tests saved to {run_json}")
    print(f"[SUCCESS] Predictions saved in {preds_dir} ({len(model_predictions)} .npy files)")


if __name__ == "__main__":
    main()
