import os
import json
import numpy as np
import joblib

os.environ["LOKY_MAX_CPU_COUNT"] = "4"

print("=== CHECKING ML RUNS FOR D1 AND D2 ===")
base = 'thesis_pipeline/ML/runs'
runs = sorted(os.listdir(base))

d1_runs = []
d2_runs = []

for r in runs:
    r_path = os.path.join(base, r)
    if not os.path.isdir(r_path):
        continue
    y_test_path = os.path.join(r_path, 'y_test.npy')
    bp_path = os.path.join(r_path, 'best_params.json')
    model_path = os.path.join(r_path, 'models', 'LinearSVC.pkl')
    
    if os.path.exists(y_test_path):
        y_test = np.load(y_test_path)
        n_test = len(y_test)
        
        bp_linear = None
        if os.path.exists(bp_path):
            with open(bp_path, 'r') as f:
                bp = json.load(f)
                bp_linear = bp.get('LinearSVC', bp.get('linear_svc', None))
                
        print(f"Run {r:<30} | Test samples: {n_test:<6} | LinearSVC in best_params: {bp_linear}")
        if n_test == 3727:
            d1_runs.append((r, r_path))
        elif n_test == 16498:
            d2_runs.append((r, r_path))

print(f"\nD1 runs (n=3727): {[x[0] for x in d1_runs]}")
print(f"D2 runs (n=16498): {[x[0] for x in d2_runs]}")

# Also check thesis_pipeline/ML/latest
latest_y = np.load('thesis_pipeline/ML/latest/y_test.npy')
print(f"thesis_pipeline/ML/latest test samples: {len(latest_y)}")

def inspect_run_linear_svc(run_name, run_path):
    print(f"\n==========================================")
    print(f"DETAILS FOR {run_name} ({run_path}):")
    bp_path = os.path.join(run_path, 'best_params.json')
    if os.path.exists(bp_path):
        with open(bp_path, 'r') as f:
            bp = json.load(f)
            print(f"--- best_params.json ---")
            print(json.dumps(bp.get('LinearSVC', {}), indent=2))
            
    res_path = os.path.join(run_path, 'auto_ML_results.json')
    if os.path.exists(res_path):
        with open(res_path, 'r') as f:
            res = json.load(f)
            if 'LinearSVC' in res:
                print(f"--- auto_ML_results.json [LinearSVC] ---")
                print(json.dumps(res['LinearSVC'], indent=2))
                
    model_path = os.path.join(run_path, 'models', 'LinearSVC.pkl')
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print(f"--- LinearSVC.pkl Model Object ---")
        print(f"Type: {type(model)}")
        params = model.get_params()
        for k in ['loss', 'penalty', 'C', 'fit_intercept', 'dual', 'tol', 'max_iter', 'random_state']:
            print(f"  {k}: {params.get(k)}")

for r, p in d1_runs[-2:]:
    inspect_run_linear_svc(f"D1: {r}", p)

for r, p in d2_runs[-2:]:
    inspect_run_linear_svc(f"D2: {r}", p)

# Search for LinearSVC instantiation in all .py files
print(f"\n==========================================")
print("SEARCHING FOR LinearSVC INSTANTIATION IN CODE:")
import glob

for root, dirs, files in os.walk('.'):
    # skip venv and git
    if '.venv' in root or '.git' in root or '__pycache__' in root:
        continue
    for f in files:
        if f.endswith('.py'):
            fpath = os.path.join(root, f)
            try:
                with open(fpath, 'r', encoding='utf-8', errors='ignore') as pyf:
                    lines = pyf.readlines()
                    for idx, line in enumerate(lines, 1):
                        if 'LinearSVC(' in line:
                            print(f"{fpath}:{idx} -> {line.strip()}")
            except Exception as e:
                pass

