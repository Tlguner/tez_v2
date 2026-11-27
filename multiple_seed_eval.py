# -*- coding: utf-8 -*-
"""
Multiple Random Seeds Stability Validation Script (DL)
Trains top-N DL models across 5 different random seeds to compute mean +/- std
accuracy and F1 score, proving result stability for thesis defense.

Usage:
    python multiple_seed_eval.py <RUN_DIR>

Example:
    python multiple_seed_eval.py thesis_pipeline/DL/runs/run_2026-08-19_13-34-57
    python multiple_seed_eval.py thesis_pipeline/DL/runs/run_2026-08-14_02-44-10

Output files are written INTO the provided RUN_DIR:
    <RUN_DIR>/seed_stability_results_DL.json
    <RUN_DIR>/seed_stability_comparison_DL.png
"""

import os
import sys
import json
import io
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Force UTF-8 encoding for Windows terminal
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
if hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# ── FIX 1: CLI argument instead of hardcoded path ─────────────────────────────
if len(sys.argv) < 2:
    print("[ERROR] Usage: python multiple_seed_eval.py <RUN_DIR>")
    print("  Example: python multiple_seed_eval.py thesis_pipeline/DL/runs/run_2026-08-19_13-34-57")
    sys.exit(1)

RUN_DIR = sys.argv[1].rstrip("/\\")
if not os.path.isdir(RUN_DIR):
    print(f"[ERROR] RUN_DIR does not exist: '{RUN_DIR}'")
    sys.exit(1)

# ── FIX 2: Output files go INTO RUN_DIR, not a global shared folder ───────────
OUTPUT_JSON = os.path.join(RUN_DIR, "seed_stability_results_DL.json")
OUTPUT_PLOT = os.path.join(RUN_DIR, "seed_stability_comparison_DL.png")

print(f"[INFO] RUN_DIR  : {RUN_DIR}")
print(f"[INFO] JSON out : {OUTPUT_JSON}")
print(f"[INFO] Plot out : {OUTPUT_PLOT}")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Device   : {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

# Load auto_DL_models from repo root (always the same PyTorch definitions)
_repo_root = os.path.dirname(os.path.abspath(__file__))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

try:
    from auto_DL_models import (
        LSTMModel, BiLSTMModel, GRUModel, CNNModel,
        HybridModel, TextCNNModel, StackedLSTMModel,
        CNNLSTMModel, AutoModel
    )
    print("[INFO] auto_DL_models loaded successfully.")
except ImportError as e:
    print(f"[ERROR] Could not import auto_DL_models: {e}")
    sys.exit(1)


def load_data():
    X_train = np.load(os.path.join(RUN_DIR, "X_train.npy"))
    y_train = np.ravel(np.load(os.path.join(RUN_DIR, "y_train.npy"))).astype(int)
    X_test  = np.load(os.path.join(RUN_DIR, "X_test.npy"))
    y_test  = np.ravel(np.load(os.path.join(RUN_DIR, "y_test.npy"))).astype(int)
    return X_train, y_train, X_test, y_test


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True


# ── FIX 3: Complete build_model() covering all 9 architectures ────────────────
# ── FIX 4: raise ValueError instead of silent fallback to LSTMModel ──────────
def build_model(model_type, params, vocab_size=15000, embed_dim=128):
    """
    Instantiate the correct PyTorch model for model_type using Optuna best_params.
    params: dict with keys like lr, units, filters, dropout_rate, num_heads, kernel_size.
    Raises ValueError if model_type is not recognised.
    """
    mt = model_type.lower().strip()
    units       = params.get("units", 128)
    dropout     = params.get("dropout_rate", 0.2)
    filters     = params.get("filters", 64)
    num_heads   = params.get("num_heads", 4)
    kernel_size = params.get("kernel_size", 3)

    if mt == "text_cnn":
        return TextCNNModel(vocab_size=vocab_size, embed_dim=embed_dim,
                            filters=filters, dropout_rate=dropout)
    elif mt == "hybrid":
        return HybridModel(vocab_size=vocab_size, embed_dim=embed_dim,
                           filters=filters, units=units, dropout_rate=dropout)
    elif mt == "bilstm":
        return BiLSTMModel(vocab_size=vocab_size, embed_dim=embed_dim,
                           units=units, dropout_rate=dropout)
    elif mt == "auto_model":
        return AutoModel(vocab_size=vocab_size, embed_dim=embed_dim,
                         units=units, dropout_rate=dropout)
    elif mt == "lstm":
        return LSTMModel(vocab_size=vocab_size, embed_dim=embed_dim,
                         units=units, dropout_rate=dropout)
    elif mt == "gru":
        return GRUModel(vocab_size=vocab_size, embed_dim=embed_dim,
                        units=units, dropout_rate=dropout)
    elif mt == "cnn":
        return CNNModel(vocab_size=vocab_size, embed_dim=embed_dim,
                        filters=filters, dropout_rate=dropout)
    elif mt in ("stacked_lstm", "stackedlstm"):
        return StackedLSTMModel(vocab_size=vocab_size, embed_dim=embed_dim,
                                units=units, dropout_rate=dropout)
    elif mt in ("cnn_lstm", "cnnlstm"):
        return CNNLSTMModel(vocab_size=vocab_size, embed_dim=embed_dim,
                            filters=filters, units=units, dropout_rate=dropout)
    else:
        raise ValueError(
            f"[ERROR] Unknown model_type: '{model_type}'. "
            f"Must be one of: text_cnn, hybrid, bilstm, auto_model, lstm, "
            f"gru, cnn, stacked_lstm, cnn_lstm"
        )


def train_and_eval_seed(model_type, X_train, y_train, X_test, y_test,
                         seed, params=None, epochs=4, batch_size=256):
    if params is None:
        params = {}
    set_seed(seed)

    model = build_model(model_type, params).to(device)
    lr = params.get("lr", 0.001)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.long),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=0)

    model.train()
    for epoch in range(epochs):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

    # Eval in batches
    model.eval()
    X_test_tensor = torch.tensor(X_test, dtype=torch.long)
    all_probs = []
    with torch.no_grad():
        for i in range(0, len(X_test_tensor), 512):
            batch_x = X_test_tensor[i:i+512].to(device)
            outputs = model(batch_x)
            if outputs.shape[-1] == 1:
                probs = outputs.squeeze(-1)
            else:
                probs = torch.softmax(outputs, dim=-1)[:, 1]
            all_probs.append(probs.cpu().numpy())

    proba = np.concatenate(all_probs).ravel()
    preds = (proba >= 0.5).astype(int)

    return {
        "accuracy":  float(accuracy_score(y_test, preds)),
        "f1":        float(f1_score(y_test, preds, zero_division=0)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall":    float(recall_score(y_test, preds, zero_division=0)),
    }


def select_top_models(run_dir, n=4):
    """
    Dynamically pick the top-N models by F1 (fallback: accuracy) from
    auto_ML_results.json in run_dir.  Maps JSON keys → build_model() keys.
    Returns a list of model_type strings.
    """
    # Full name_map: covers all 9 architectures in any capitalisation
    name_map = {
        "text_cnn":     "text_cnn",
        "textcnn":      "text_cnn",
        "hybrid":       "hybrid",
        "bilstm":       "bilstm",
        "bidirectional": "bilstm",
        "auto_model":   "auto_model",
        "automodel":    "auto_model",
        "lstm":         "lstm",
        "gru":          "gru",
        "cnn":          "cnn",
        "stacked_lstm": "stacked_lstm",
        "stackedlstm":  "stacked_lstm",
        "cnn_lstm":     "cnn_lstm",
        "cnnlstm":      "cnn_lstm",
    }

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
        clean = raw_name.lower().replace("-", "_").replace(" ", "_")
        matched = None
        for key, canonical in name_map.items():
            if key in clean and canonical not in selected:
                matched = canonical
                break
        if matched:
            selected.append(matched)
        if len(selected) == n:
            break

    if len(selected) < 2:
        raise RuntimeError(
            f"Could not resolve at least 2 model names from auto_ML_results.json. "
            f"Found: {selected}. Check name_map."
        )

    print(f"[DYNAMIC SELECTION] Top-{len(selected)} models from auto_ML_results.json: {selected}")
    return selected


def main():
    print("\n--- Starting Multiple Random Seeds Validation (DL) ---")
    X_train, y_train, X_test, y_test = load_data()
    print(f"[INFO] Dataset: Train={X_train.shape}, Test={X_test.shape}")

    seeds = [0, 42, 100, 555, 2026]

    # Dynamic top-4 selection — fails loudly if JSON is missing or unreadable
    target_models = select_top_models(RUN_DIR, n=4)

    # Load Optuna best_params so seed stability uses same hyperparameters as original run
    best_params_path = os.path.join(RUN_DIR, "best_params.json")
    all_best_params = {}
    if os.path.exists(best_params_path):
        with open(best_params_path, "r", encoding="utf-8") as f:
            all_best_params = json.load(f)
        print(f"[INFO] Loaded best_params.json ({len(all_best_params)} model entries)")
    else:
        print("[WARN] best_params.json not found — using default lr=0.001 and architecture defaults")

    summary_results = {}

    for mtype in target_models:
        # Get Optuna-tuned params for this model (fallback to empty dict = defaults)
        model_params = all_best_params.get(mtype, {})
        lr_used = model_params.get("lr", 0.001)
        print(f"\n[EVAL] Model '{mtype}' | lr={lr_used:.6f} | across {len(seeds)} random seeds...")
        seed_accs, seed_f1s, seed_details = [], [], []

        t0 = time.time()
        for seed in seeds:
            res = train_and_eval_seed(
                mtype, X_train, y_train, X_test, y_test,
                seed=seed, params=model_params
            )
            seed_accs.append(res["accuracy"])
            seed_f1s.append(res["f1"])
            seed_details.append({
                "seed": seed,
                "accuracy": round(res["accuracy"], 4),
                "f1":       round(res["f1"], 4),
            })
            print(f"  -> Seed {seed:4d} | Acc: {res['accuracy']:.4f} | F1: {res['f1']:.4f}")

        mean_acc = float(np.mean(seed_accs))
        std_acc  = float(np.std(seed_accs))
        mean_f1  = float(np.mean(seed_f1s))
        std_f1   = float(np.std(seed_f1s))
        elapsed  = round(time.time() - t0, 2)

        summary_results[mtype] = {
            "mean_accuracy":      round(mean_acc, 4),
            "std_accuracy":       round(std_acc, 4),
            "formatted_accuracy": f"{mean_acc*100:.2f}% ± {std_acc*100:.2f}%",
            "mean_f1":            round(mean_f1, 4),
            "std_f1":             round(std_f1, 4),
            "formatted_f1":       f"{mean_f1*100:.2f}% ± {std_f1*100:.2f}%",
            "execution_time_seconds": elapsed,
            "seed_runs": seed_details,
        }
        print(f" ==> {mtype:12s} Mean Acc: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%"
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

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(model_names, means, yerr=stds, capsize=5,
                  color=colours[:len(model_names)], alpha=0.85)
    ax.set_ylim(0.90, 1.0)
    ax.set_title("Model Accuracy Stability Across 5 Random Seeds (Mean ± Std)",
                 fontsize=13, fontweight='bold')
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.5, axis='y')

    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.005,
            f"{mean*100:.2f}%\n(±{std*100:.2f}%)",
            ha='center', va='bottom', fontsize=10, fontweight='bold'
        )

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=300)
    plt.close()
    print(f"[SAVED] Plot → {OUTPUT_PLOT}")

    print("\n[SUCCESS] Multiple seed evaluation complete.")


if __name__ == "__main__":
    main()
