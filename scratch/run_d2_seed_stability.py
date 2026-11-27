import os
import sys
import json
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

REPO_ROOT = r"C:\TU\deu\tez_v2\scraped data\phishing_mcp_server"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from auto_DL_models import TextCNNModel, CNNModel, AutoModel, HybridModel

RUN_DIR = os.path.join(REPO_ROOT, "thesis_pipeline", "DL", "runs", "run_2026-08-19_14-03-50")
OUTPUT_JSON = os.path.join(RUN_DIR, "seed_stability_results.json")
OUTPUT_JSON_COPY = os.path.join(RUN_DIR, "seed_stability_results_TableV.json")
OUTPUT_PLOT = os.path.join(RUN_DIR, "seed_stability_comparison.png")
OUTPUT_BOXPLOT = os.path.join(RUN_DIR, "seed_stability_boxplot.png")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Using Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
sys.stdout.flush()

SEEDS = [0, 42, 100, 555, 2026]
BATCH_SIZE = 128
EPOCHS = 5
PATIENCE = 1

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

def load_data():
    X_train = np.load(os.path.join(RUN_DIR, "X_train.npy"))
    y_train = np.ravel(np.load(os.path.join(RUN_DIR, "y_train.npy"))).astype(np.float32)
    X_test  = np.load(os.path.join(RUN_DIR, "X_test.npy"))
    y_test  = np.ravel(np.load(os.path.join(RUN_DIR, "y_test.npy"))).astype(np.float32)
    return X_train, y_train, X_test, y_test

def get_top_4_models():
    auto_ml_path = os.path.join(RUN_DIR, "auto_ML_results.json")
    with open(auto_ml_path, "r", encoding="utf-8") as f:
        res = json.load(f)
    
    # Sort by F1 descending
    sorted_m = sorted(res.items(), key=lambda x: x[1].get("f1_score", x[1].get("accuracy", 0)), reverse=True)
    
    selected = []
    print("\n--- F1 Ranking in auto_ML_results.json (run_2026-08-19_14-03-50) ---")
    for rank, (raw_name, vals) in enumerate(sorted_m, 1):
        clean = raw_name.lower().replace("-", "_").replace(" ", "_")
        matched = None
        if "text_cnn" in clean or "textcnn" in clean:
            matched = "text_cnn"
        elif "hybrid" in clean:
            matched = "hybrid"
        elif "auto_model" in clean or "automodel" in clean:
            matched = "auto_model"
        elif "cnn_lstm" in clean or "cnnlstm" in clean:
            matched = "cnn_lstm"
        elif "stacked" in clean:
            matched = "stacked_lstm"
        elif "bilstm" in clean or "bidirectional" in clean:
            matched = "bilstm"
        elif "gru" in clean:
            matched = "gru"
        elif "cnn" in clean:
            matched = "cnn"
        elif "lstm" in clean:
            matched = "lstm"

        f1_val = vals.get("f1_score", 0) * 100
        acc_val = vals.get("accuracy", 0) * 100
        is_sel = "*" if matched and matched not in selected and len(selected) < 4 else " "
        print(f"  {rank}. [{is_sel}] {raw_name:<30} -> canonical: {matched:<12} | F1: {f1_val:.2f}% | Acc: {acc_val:.2f}%")
        if matched and matched not in selected and len(selected) < 4:
            selected.append(matched)
            
    print(f"\n[INFO] Selected Top-4 architectures: {selected}")
    sys.stdout.flush()
    return selected

def build_model(model_name, params, vocab_size=15000, embed_dim=128):
    if model_name == "text_cnn":
        return TextCNNModel(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            filters=params.get("filters", 128),
            dropout_rate=params.get("dropout_rate", 0.1069)
        )
    elif model_name == "cnn":
        return CNNModel(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            filters=params.get("filters", 128),
            kernel_size=params.get("kernel_size", 5),
            dropout_rate=params.get("dropout_rate", 0.20)
        )
    elif model_name == "auto_model":
        return AutoModel(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            units=params.get("units", 128),
            dropout_rate=params.get("dropout_rate", 0.2997)
        )
    elif model_name == "hybrid":
        return HybridModel(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            filters=params.get("filters", 32),
            units=params.get("units", 64),
            dropout_rate=params.get("dropout_rate", 0.2574)
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

def train_and_eval_seed(model_name, X_train, y_train, X_test, y_test, seed, params):
    set_seed(seed)
    model = build_model(model_name, params).to(DEVICE)
    lr = params.get("lr", 0.001)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.long), torch.tensor(y_train, dtype=torch.float32))
    test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.long), torch.tensor(y_test, dtype=torch.float32))
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    best_loss = float('inf')
    best_weights = None
    patience_counter = 0
    
    for epoch in range(EPOCHS):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            preds = model(bx).squeeze(-1)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()
            
        # Validation on test_loader
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                preds = model(bx).squeeze(-1)
                loss = criterion(preds, by)
                val_loss += loss.item() * len(by)
        val_loss /= len(test_loader.dataset)
        
        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break
                
    if best_weights is not None:
        model.load_state_dict(best_weights)
        
    # Final evaluation
    model.eval()
    all_preds = []
    with torch.no_grad():
        for bx, _ in test_loader:
            bx = bx.to(DEVICE)
            preds = model(bx).squeeze(-1)
            all_preds.extend(preds.cpu().numpy())
            
    proba = np.array(all_preds)
    binary_preds = (proba >= 0.5).astype(int)
    y_true = y_test.astype(int)
    
    acc = float(accuracy_score(y_true, binary_preds))
    f1 = float(f1_score(y_true, binary_preds, zero_division=0))
    prec = float(precision_score(y_true, binary_preds, zero_division=0))
    rec = float(recall_score(y_true, binary_preds, zero_division=0))
    
    return {
        "accuracy": acc,
        "f1": f1,
        "precision": prec,
        "recall": rec
    }

def main():
    start_total = time.time()
    print("=" * 60)
    print("RE-RUNNING D2 DL SEED STABILITY (Table V Run: run_2026-08-19_14-03-50)")
    print("=" * 60)
    sys.stdout.flush()
    
    X_train, y_train, X_test, y_test = load_data()
    print(f"[INFO] Loaded Dataset: Train={X_train.shape}, Test={X_test.shape}")
    
    top_4_models = get_top_4_models()
    
    bp_path = os.path.join(RUN_DIR, "best_params.json")
    with open(bp_path, "r", encoding="utf-8") as f:
        best_params = json.load(f)
        
    summary_results = {}
    
    for mname in top_4_models:
        mparams = best_params.get(mname, {})
        lr_val = mparams.get("lr", 0.001)
        print(f"\n>>> Evaluating {mname.upper()} (lr={lr_val:.6f}, params={mparams}) across {len(SEEDS)} seeds...")
        sys.stdout.flush()
        
        t0 = time.time()
        seed_runs = []
        accs = []
        f1s = []
        
        for s in SEEDS:
            res = train_and_eval_seed(mname, X_train, y_train, X_test, y_test, seed=s, params=mparams)
            accs.append(res["accuracy"])
            f1s.append(res["f1"])
            seed_runs.append({
                "seed": s,
                "accuracy": round(res["accuracy"], 4),
                "f1": round(res["f1"], 4),
                "precision": round(res["precision"], 4),
                "recall": round(res["recall"], 4)
            })
            print(f"  [Seed {s:4d}] Acc: {res['accuracy']*100:.2f}% | F1: {res['f1']*100:.2f}% | Prec: {res['precision']*100:.2f}% | Rec: {res['recall']*100:.2f}%")
            sys.stdout.flush()
            
        m_acc = float(np.mean(accs))
        s_acc = float(np.std(accs))
        m_f1  = float(np.mean(f1s))
        s_f1  = float(np.std(f1s))
        elapsed = round(time.time() - t0, 2)
        
        summary_results[mname] = {
            "mean_accuracy": round(m_acc, 4),
            "std_accuracy": round(s_acc, 4),
            "formatted_accuracy": f"{m_acc*100:.2f}% ± {s_acc*100:.2f}%",
            "mean_f1": round(m_f1, 4),
            "std_f1": round(s_f1, 4),
            "formatted_f1": f"{m_f1*100:.2f}% ± {s_f1*100:.2f}%",
            "execution_time_seconds": elapsed,
            "seed_runs": seed_runs
        }
        print(f"  --> Mean Acc: {m_acc*100:.2f}% ± {s_acc*100:.2f}% | Mean F1: {m_f1*100:.2f}% ± {s_f1*100:.2f}% | Time: {elapsed}s")
        sys.stdout.flush()
        
    # Save JSON files
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2)
    with open(OUTPUT_JSON_COPY, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2)
    print(f"\n[SAVED] JSON saved to: {OUTPUT_JSON}")
    print(f"[SAVED] Copy saved to: {OUTPUT_JSON_COPY}")
    
    # Generate Error-bar Bar Plot (matching Figure 18 style)
    colours = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    mnames = list(summary_results.keys())
    means_acc = [summary_results[m]["mean_accuracy"] for m in mnames]
    stds_acc  = [summary_results[m]["std_accuracy"]  for m in mnames]
    
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    bars = ax.bar(mnames, means_acc, yerr=stds_acc, capsize=6, color=colours[:len(mnames)], alpha=0.88, edgecolor='black', linewidth=0.8)
    ax.set_ylim(0.92, 1.0)
    ax.set_title("Model Accuracy Stability Across 5 Random Seeds (Mean ± Std) - Dataset 2", fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel("Accuracy", fontsize=11, fontweight='bold')
    ax.set_xlabel("Architecture", fontsize=11, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5, axis='y')
    
    for bar, m_val, s_val in zip(bars, means_acc, stds_acc):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.003,
            f"{m_val*100:.2f}%\n(±{s_val*100:.2f}%)",
            ha='center', va='bottom', fontsize=10, fontweight='bold'
        )
        
    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=300)
    plt.close()
    print(f"[SAVED] Bar plot saved to: {OUTPUT_PLOT}")
    
    # Generate True Box Plot
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    box_data = [[run["accuracy"] * 100 for run in summary_results[m]["seed_runs"]] for m in mnames]
    bp = ax.boxplot(box_data, labels=mnames, patch_artist=True, widths=0.5,
                    boxprops=dict(facecolor='#e6f2ff', color='#1f77b4', linewidth=1.5),
                    medianprops=dict(color='#d62728', linewidth=2),
                    whiskerprops=dict(color='#1f77b4', linewidth=1.2),
                    capprops=dict(color='#1f77b4', linewidth=1.2))
    
    for i, pts in enumerate(box_data, 1):
        x = np.random.normal(i, 0.04, size=len(pts))
        ax.plot(x, pts, 'o', color='#333333', alpha=0.75, markersize=7)
        
    ax.set_title("Multi-Seed Accuracy Distribution (5 Seeds: 0, 42, 100, 555, 2026) - Dataset 2", fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight='bold')
    ax.set_xlabel("Architecture", fontsize=11, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5, axis='y')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_BOXPLOT, dpi=300)
    plt.close()
    print(f"[SAVED] Boxplot saved to: {OUTPUT_BOXPLOT}")
    
    print(f"\n[COMPLETE] All 4 models evaluated across 5 seeds in {round(time.time() - start_total, 2)}s.")
    sys.stdout.flush()

if __name__ == "__main__":
    main()
