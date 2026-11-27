import os, sys, json, torch, torch.nn as nn, numpy as np, joblib, scipy.sparse as sp
from scipy.stats import chi2

sys.path.insert(0, os.path.abspath("."))
from auto_DL_models import *

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def forward_pytorch(m, bx):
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

def get_dl_preds(model_path, X_arr):
    m = torch.load(model_path, map_location=device, weights_only=False).eval()
    if not hasattr(m, 'pool'):
        m.pool = nn.AdaptiveMaxPool1d(1)
    if not hasattr(m, 'relu'):
        m.relu = nn.ReLU()
    X_t = torch.tensor(X_arr, dtype=torch.long)
    probs = []
    with torch.no_grad():
        for i in range(0, len(X_t), 512):
            bx = X_t[i:i+512].to(device)
            out = forward_pytorch(m, bx)
            if out.shape[-1] == 1:
                probs.append(out.squeeze(-1).cpu().numpy())
            else:
                probs.append(torch.softmax(out, dim=-1)[:, 1].cpu().numpy())
    pr = np.concatenate(probs).ravel()
    return (pr >= 0.5).astype(int)

def run_mcnemar(preds_A, preds_B, y_true):
    cA = (preds_A == y_true)
    cB = (preds_B == y_true)
    a = int(np.sum(cA & cB))
    b = int(np.sum(cA & (~cB)))
    c = int(np.sum((~cA) & cB))
    d = int(np.sum((~cA) & (~cB)))
    stat = float(((abs(b - c) - 1) ** 2) / (b + c)) if (b + c) > 0 else 0.0
    p_val = float(chi2.sf(stat, df=1)) if (b + c) > 0 else 1.0
    return a, b, c, d, stat, p_val

# 1. DL-82 (Dataset 2, N=16,498)
dl82_dir = 'thesis_pipeline/DL/runs/run_2026-08-19_14-03-50'
X_te_82 = np.load(os.path.join(dl82_dir, 'X_test.npy'))
y_te_82 = np.ravel(np.load(os.path.join(dl82_dir, 'y_test.npy'))).astype(int)

print('=== DL-82 (Dataset 2, N=16,498, run_2026-08-19_14-03-50) ===')
preds_82 = {}
for name in ['text_cnn', 'cnn', 'auto_model', 'hybrid', 'bilstm', 'gru', 'cnn_lstm', 'lstm', 'stacked_lstm']:
    preds = get_dl_preds(os.path.join(dl82_dir, 'models', f'{name}.h5'), X_te_82)
    preds_82[name] = preds
    print(f'  {name:15s}: acc={np.mean(preds == y_te_82)*100:.2f}%')

print('\n--- REAL McNemar Tests on DL-82 (TextCNN vs others) ---')
for other in ['cnn', 'auto_model', 'hybrid', 'bilstm', 'gru', 'cnn_lstm', 'lstm', 'stacked_lstm']:
    a, b, c, d, stat, p = run_mcnemar(preds_82['text_cnn'], preds_82[other], y_te_82)
    print(f'  TextCNN vs {other:12s} | a={a:5d}, b={b:4d}, c={c:4d}, d={d:3d} | chi2={stat:8.4f} | p={p:.4e}')

# Also compare TextCNN (DL-82) vs LinearSVC (ML-82) on identical y_test!
ml82_dir = 'thesis_pipeline/ML/runs/run_2026-08-13_16-34-25'
X_ml_82 = sp.load_npz(os.path.join(ml82_dir, 'X_test.npz'))
y_ml_82 = np.ravel(np.load(os.path.join(ml82_dir, 'y_test.npy'))).astype(int)
assert np.array_equal(y_te_82, y_ml_82), "Labels differ!"
svc_82 = joblib.load(os.path.join(ml82_dir, 'models', 'LinearSVC.pkl'))
preds_svc_82 = svc_82.predict(X_ml_82)
print(f'\n  LinearSVC (ML-82): acc={np.mean(preds_svc_82 == y_ml_82)*100:.2f}%')
a, b, c, d, stat, p = run_mcnemar(preds_svc_82, preds_82['text_cnn'], y_ml_82)
print(f'  LinearSVC vs TextCNN    | a={a:5d}, b={b:4d}, c={c:4d}, d={d:3d} | chi2={stat:8.4f} | p={p:.4f}')

# 2. DL-18 (Dataset 1, N=3,727)
dl18_dir = 'thesis_pipeline/DL/runs/run_2026-08-19_13-34-57'
X_te_18 = np.load(os.path.join(dl18_dir, 'X_test.npy'))
y_te_18 = np.ravel(np.load(os.path.join(dl18_dir, 'y_test.npy'))).astype(int)

print('\n=== DL-18 (Dataset 1, N=3,727, run_2026-08-19_13-34-57) ===')
preds_18 = {}
for name in ['text_cnn', 'cnn', 'auto_model', 'hybrid', 'bilstm', 'gru', 'cnn_lstm', 'lstm', 'stacked_lstm']:
    preds = get_dl_preds(os.path.join(dl18_dir, 'models', f'{name}.h5'), X_te_18)
    preds_18[name] = preds
    print(f'  {name:15s}: acc={np.mean(preds == y_te_18)*100:.2f}%')

print('\n--- REAL McNemar Tests on DL-18 (TextCNN vs others) ---')
for other in ['cnn', 'auto_model', 'hybrid', 'bilstm', 'gru', 'cnn_lstm', 'lstm', 'stacked_lstm']:
    a, b, c, d, stat, p = run_mcnemar(preds_18['text_cnn'], preds_18[other], y_te_18)
    print(f'  TextCNN vs {other:12s} | a={a:5d}, b={b:4d}, c={c:4d}, d={d:3d} | chi2={stat:8.4f} | p={p:.4e}')

