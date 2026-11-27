import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import sys
import joblib
import scipy.sparse
import numpy as np
import torch
import shap

print("=== 1. DIAGNOSING D1 ML SHAP (run_2026-08-13_10-50-39) ===")
d1_dir = 'thesis_pipeline/ML/runs/run_2026-08-13_10-50-39'
X_test_d1 = scipy.sparse.load_npz(f'{d1_dir}/X_test.npz')
for mname in ['RandomForestClassifier', 'auto_model']:
    mpath = f'{d1_dir}/models/{mname}.pkl'
    if os.path.exists(mpath):
        m = joblib.load(mpath)
        print(f"Model {mname}: {type(m)}")
        try:
            X_sample_dense = X_test_d1[:50].toarray()
            expl = shap.TreeExplainer(m)
            sv = expl.shap_values(X_sample_dense)
            print(f"  -> SHAP Success for {mname}! type(sv)={type(sv)}")
        except Exception as e:
            print(f"  -> SHAP Failed for {mname}: {e}")

print("\n=== 2. DIAGNOSING DL SHAP (run_2026-08-19_14-03-50) ===")
dl_dir = 'thesis_pipeline/DL/runs/run_2026-08-19_14-03-50'
X_test_dl = np.load(f'{dl_dir}/X_test.npy')
sys.path.insert(0, os.path.abspath(f'{dl_dir}/models'))
from auto_DL_models import *

# Let's test on text_cnn (the champion model in D2)
dl_model = torch.load(f'{dl_dir}/models/text_cnn.h5', map_location='cpu', weights_only=False)
dl_model.eval()
print(f"Loaded text_cnn: {type(dl_model)}")

bg = torch.tensor(X_test_dl[:10], dtype=torch.long)
sample = torch.tensor(X_test_dl[:15], dtype=torch.long)

print("Testing DeepExplainer on text_cnn:")
try:
    exp = shap.DeepExplainer(dl_model, bg)
    print("  -> DeepExplainer initialized successfully")
except Exception as e:
    print(f"  -> DeepExplainer failed: {e}")

print("Testing GradientExplainer on text_cnn:")
try:
    exp = shap.GradientExplainer(dl_model, bg)
    print("  -> GradientExplainer initialized successfully")
except Exception as e:
    print(f"  -> GradientExplainer failed: {e}")

# Also test on auto_model (BiGRU + MultiheadAttention)
auto_m = torch.load(f'{dl_dir}/models/auto_model.h5', map_location='cpu', weights_only=False)
auto_m.eval()
print("\nTesting DeepExplainer on auto_model (BiGRU + Attn):")
try:
    exp = shap.DeepExplainer(auto_m, bg)
    print("  -> DeepExplainer initialized successfully")
except Exception as e:
    print(f"  -> DeepExplainer failed: {e}")

print("Testing GradientExplainer on auto_model:")
try:
    exp = shap.GradientExplainer(auto_m, bg)
    print("  -> GradientExplainer initialized successfully")
except Exception as e:
    print(f"  -> GradientExplainer failed: {e}")
