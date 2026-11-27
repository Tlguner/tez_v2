import json

def print_mcnemar(path, title):
    print("=" * 10, title, "=" * 10)
    with open(path) as f:
        d = json.load(f)
    for row in d:
        p = row['pair']
        stat = row.get('statistic', 0)
        pval = row.get('p_value_formatted', str(row.get('p_value')))
        sig = row.get('significant_at_005', False)
        acc_a = row.get('accuracy_A', 0)
        acc_b = row.get('accuracy_B', 0)
        cm = row.get('contingency_matrix', {})
        b = cm.get('b')
        c = cm.get('c')
        print(f"{p:<45} | chi2={stat:8.4f} | p={pval:<12} | sig={str(sig):<5} | acc: {acc_a*100:.2f}% vs {acc_b*100:.2f}% | (b={b}, c={c})")

print_mcnemar('thesis_pipeline/ML/runs/run_2026-08-13_16-34-25/mcnemar_test_results.json', 'D2 Classical ML')
print()
print_mcnemar('thesis_pipeline/DL/runs/run_2026-08-19_14-03-50/mcnemar_test_results.json', 'D2 Deep Learning')
