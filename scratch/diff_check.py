import subprocess
import json

old_raw = subprocess.check_output(['git', 'show', '062c90d:cross_dataset_results_proper.json']).decode('utf-8')
old_data = json.loads(old_raw)

with open('cross_dataset_results_proper.json') as f:
    new_data = json.load(f)

print('=== 1. CHECK TABLE 6a (ML D2 -> D1) ===')
old_6a = old_data['ML_hybrid_cross_dataset']['D2_models_tested_on_D1']['models']
new_6a = new_data['ML_hybrid_cross_dataset']['D2_models_tested_on_D1']['models']
diffs_6a = []
for m in old_6a:
    if old_6a[m] != new_6a.get(m):
        diffs_6a.append((m, old_6a[m], new_6a.get(m)))
print(f'Differences count in Table 6a: {len(diffs_6a)}')

print('\n=== 2. CHECK TABLE 6b (ML D1 -> D2) ===')
old_6b = old_data['ML_hybrid_cross_dataset']['D1_models_tested_on_D2']['models']
new_6b = new_data['ML_hybrid_cross_dataset']['D1_models_tested_on_D2']['models']
diffs_6b = []
for m in old_6b:
    if old_6b[m] != new_6b.get(m):
        diffs_6b.append((m, old_6b[m], new_6b.get(m)))
print(f'Differences count in Table 6b: {len(diffs_6b)}')

print('\n=== 3. CHECK TABLE 6d (DL D1 -> D2) ===')
old_6d = old_data['DL_cross_dataset']['D1_models_tested_on_D2']['models']
new_6d = new_data['DL_cross_dataset']['D1_models_tested_on_D2']['models']
for m in old_6d:
    o_acc = old_6d[m]['cross_domain_accuracy']
    n_acc = new_6d[m]['cross_domain_accuracy']
    print(f"{m:12s}: Old Cross={o_acc*100:.2f}%, New Cross={n_acc*100:.2f}% (diff: {(n_acc-o_acc)*100:+.2f} pp)")

print('\n=== 4. CHECK TABLE 6c (DL D2 -> D1) [THE TARGET UPDATE] ===')
old_6c = old_data['DL_cross_dataset']['D2_models_tested_on_D1']['models']
new_6c = new_data['DL_cross_dataset']['D2_models_tested_on_D1']['models']
header = f"{'Model':12s} | {'Old In':>7s} -> {'New In':>7s} | {'Old Cross':>9s} -> {'New Cross':>9s} | {'Old Prec':>8s} -> {'New Prec':>8s} | {'Old Rec':>7s} -> {'New Rec':>7s} | {'Old F1':>6s} -> {'New F1':>6s} | {'Old AUC':>7s} -> {'New AUC':>7s}"
print(header)
print('-' * len(header))
for m in ['AUTO_MODEL', 'TEXT_CNN', 'CNN', 'HYBRID', 'CNN_LSTM', 'GRU', 'BILSTM', 'LSTM', 'STACKED_LSTM']:
    o = old_6c[m]
    n = new_6c[m]
    print(f"{m:12s} | {o['in_domain_accuracy']*100:6.2f}% -> {n['in_domain_accuracy']*100:6.2f}% | {o['cross_domain_accuracy']*100:8.2f}% -> {n['cross_domain_accuracy']*100:8.2f}% | {o['precision']*100:7.2f}% -> {n['precision']*100:7.2f}% | {o['recall']*100:6.2f}% -> {n['recall']*100:6.2f}% | {o['f1']*100:5.2f}% -> {n['f1']*100:5.2f}% | {o['auc']:7.4f} -> {n['auc']:7.4f}")

