import os
import re
import json
import pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def run_analysis():
    print("Loading datasets...")
    d1_path = 'thesis_pipeline/DL/runs/run_2026-08-19_13-34-57/cleaned_dataset.csv'
    d2_path = 'thesis_pipeline/DL/runs/run_2026-08-19_14-03-50/cleaned_dataset.csv'
    
    d1 = pd.read_csv(d1_path)
    d2 = pd.read_csv(d2_path)
    
    d1_legit = d1[d1['label'] == 0]['text'].fillna("").astype(str)
    d1_phish = d1[d1['label'] == 1]['text'].fillna("").astype(str)
    
    d2_legit = d2[d2['label'] == 0]['text'].fillna("").astype(str)
    d2_phish = d2[d2['label'] == 1]['text'].fillna("").astype(str)
    
    print(f"D1 Legit: {len(d1_legit)}, Phish: {len(d1_phish)}")
    print(f"D2 Legit: {len(d2_legit)}, Phish: {len(d2_phish)}")
    
    # 1. Stopwords definition
    # Standard sklearn stop words
    std_stopwords = set(ENGLISH_STOP_WORDS)
    
    # Custom stopwords used in thesis_visualizer.py
    viz_stopwords = set(ENGLISH_STOP_WORDS).union({"subject", "re", "email", "cc", "hpl", "ect", "enron", "hou", "com"})
    
    # Let's count words using regex \b[a-zA-Z]{2,}\b lowercased
    def get_word_freqs(series, stopwords):
        counter = Counter()
        for text in series:
            words = re.findall(r'\b[a-zA-Z]{2,}\b', text.lower())
            filtered = [w for w in words if w not in stopwords and not w.isdigit()]
            counter.update(filtered)
        return counter

    print("\n--- Computing Top 20 for D1 Legit (Standard English Stopwords) ---")
    d1_legit_cnt_std = get_word_freqs(d1_legit, std_stopwords)
    for rank, (w, c) in enumerate(d1_legit_cnt_std.most_common(20), 1):
        print(f"{rank:2d}. {w:<15} : {c:>7d}")

    print("\n--- Computing Top 20 for D1 Legit (Custom Visualizer Stopwords) ---")
    d1_legit_cnt_viz = get_word_freqs(d1_legit, viz_stopwords)
    for rank, (w, c) in enumerate(d1_legit_cnt_viz.most_common(20), 1):
        print(f"{rank:2d}. {w:<15} : {c:>7d}")

    print("\n--- Computing Top 20 for D2 Legit (Standard English Stopwords) ---")
    d2_legit_cnt_std = get_word_freqs(d2_legit, std_stopwords)
    for rank, (w, c) in enumerate(d2_legit_cnt_std.most_common(20), 1):
        print(f"{rank:2d}. {w:<15} : {c:>7d}")

    print("\n--- Computing Top 20 for D2 Legit (Custom Visualizer Stopwords) ---")
    d2_legit_cnt_viz = get_word_freqs(d2_legit, viz_stopwords)
    for rank, (w, c) in enumerate(d2_legit_cnt_viz.most_common(20), 1):
        print(f"{rank:2d}. {w:<15} : {c:>7d}")

    # 2. Academic words analysis: "linguistic", "workshop", "conference", "university"
    academic_words = ["linguistic", "workshop", "conference", "university"]
    # Also check plural forms: linguistics, workshops, conferences, universities
    academic_patterns = {
        "linguistic (exact)": r'\blinguistic\b',
        "linguistic* (incl linguistics)": r'\blinguistics?\b',
        "workshop (exact)": r'\bworkshop\b',
        "workshop* (incl workshops)": r'\bworkshops?\b',
        "conference (exact)": r'\bconference\b',
        "conference* (incl conferences)": r'\bconferences?\b',
        "university (exact)": r'\buniversity\b',
        "university* (incl universities)": r'\b(university|universities)\b'
    }
    
    print("\n--- Exact Academic Words Frequency in D1 & D2 ---")
    for name, pat in academic_patterns.items():
        regex = re.compile(pat, re.IGNORECASE)
        d1_l_count = d1_legit.str.contains(regex).sum()
        d2_l_count = d2_legit.str.contains(regex).sum()
        d1_p_count = d1_phish.str.contains(regex).sum()
        d2_p_count = d2_phish.str.contains(regex).sum()
        print(f"{name:<30} | D1 Legit: {d1_l_count:5d}/{len(d1_legit)} ({d1_l_count/len(d1_legit)*100:6.2f}%) | D2 Legit: {d2_l_count:5d}/{len(d2_legit)} ({d2_l_count/len(d2_legit)*100:6.2f}%) | D1 Phish: {d1_p_count:4d} | D2 Phish: {d2_p_count:4d}")

    # Combined / Union presence of at least one word
    union_exact_pat = re.compile(r'\b(linguistic|workshop|conference|university)\b', re.IGNORECASE)
    union_stem_pat = re.compile(r'\b(linguistic|linguistics|workshop|workshops|conference|conferences|university|universities)\b', re.IGNORECASE)
    
    d1_u_exact = d1_legit.str.contains(union_exact_pat).sum()
    d2_u_exact = d2_legit.str.contains(union_exact_pat).sum()
    d1_u_stem = d1_legit.str.contains(union_stem_pat).sum()
    d2_u_stem = d2_legit.str.contains(union_stem_pat).sum()

    print("\n--- Combined (At least ONE word) ---")
    print(f"Exact ('linguistic', 'workshop', 'conference', 'university'):")
    print(f"  D1 Legit: {d1_u_exact} / {len(d1_legit)} ({d1_u_exact/len(d1_legit)*100:.2f}%)")
    print(f"  D2 Legit: {d2_u_exact} / {len(d2_legit)} ({d2_u_exact/len(d2_legit)*100:.2f}%)")
    print(f"Stemmed/Plural ('linguistics', 'workshops', 'conferences', 'universities'):")
    print(f"  D1 Legit: {d1_u_stem} / {len(d1_legit)} ({d1_u_stem/len(d1_legit)*100:.2f}%)")
    print(f"  D2 Legit: {d2_u_stem} / {len(d2_legit)} ({d2_u_stem/len(d2_legit)*100:.2f}%)")

if __name__ == '__main__':
    run_analysis()

