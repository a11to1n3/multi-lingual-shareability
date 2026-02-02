"""
Step 3: Analyze cross-linguistic topological invariance.

Key question: Are topological signatures more similar ACROSS LANGUAGES for the
SAME PHENOMENON than across different phenomena?
"""

import os
import pickle
import numpy as np
import pandas as pd
from itertools import combinations
from scipy import stats
from persim import wasserstein

from config import RESULTS_DIR, LAYERS


def pimg_distance(pimg1: np.ndarray, pimg2: np.ndarray) -> float:
    """L2 distance between persistence images."""
    return np.linalg.norm(pimg1.flatten() - pimg2.flatten())


def compute_cross_language_distances(topology_results: dict, layer_idx: int):
    """
    For each phenomenon, compute pairwise distances between languages.
    Returns DataFrame with columns: lang1, lang2, phenomenon, distance
    """
    rows = []
    languages = list(topology_results.keys())
    
    for lang1, lang2 in combinations(languages, 2):
        phenom1 = set(topology_results[lang1].keys())
        phenom2 = set(topology_results[lang2].keys())
        common_phenomena = phenom1 & phenom2
        
        for phenomenon in common_phenomena:
            try:
                pimg1 = topology_results[lang1][phenomenon][layer_idx]["pimg_good_h1"]
                pimg2 = topology_results[lang2][phenomenon][layer_idx]["pimg_good_h1"]
                dist = pimg_distance(pimg1, pimg2)
                rows.append({
                    "lang1": lang1,
                    "lang2": lang2,
                    "phenomenon": phenomenon,
                    "distance": dist,
                    "comparison_type": "same_phenomenon_cross_lang",
                })
            except KeyError:
                continue
    
    return pd.DataFrame(rows)


def compute_cross_phenomenon_distances(topology_results: dict, layer_idx: int):
    """
    For each language, compute pairwise distances between phenomena.
    Returns DataFrame with columns: lang, phenomenon1, phenomenon2, distance
    """
    rows = []
    
    for lang, phenomena in topology_results.items():
        phenom_list = list(phenomena.keys())
        for p1, p2 in combinations(phenom_list, 2):
            try:
                pimg1 = phenomena[p1][layer_idx]["pimg_good_h1"]
                pimg2 = phenomena[p2][layer_idx]["pimg_good_h1"]
                dist = pimg_distance(pimg1, pimg2)
                rows.append({
                    "lang": lang,
                    "phenomenon1": p1,
                    "phenomenon2": p2,
                    "distance": dist,
                    "comparison_type": "cross_phenomenon_same_lang",
                })
            except KeyError:
                continue
    
    return pd.DataFrame(rows)


def test_invariance(cross_lang_df: pd.DataFrame, cross_phenom_df: pd.DataFrame):
    """
    Statistical test: Are same-phenomenon cross-language distances
    smaller than cross-phenomenon same-language distances?
    """
    d_cross_lang = cross_lang_df["distance"].values
    d_cross_phenom = cross_phenom_df["distance"].values
    
    if len(d_cross_lang) < 2 or len(d_cross_phenom) < 2:
        return None, None, None
    
    # Mann-Whitney U test (non-parametric)
    stat, pval = stats.mannwhitneyu(d_cross_lang, d_cross_phenom, alternative="less")
    
    # Effect size: mean difference
    effect = d_cross_phenom.mean() - d_cross_lang.mean()
    
    return stat, pval, effect


def main():
    # Load topology results
    topo_path = os.path.join(RESULTS_DIR, "topology.pkl")
    with open(topo_path, "rb") as f:
        topology_results = pickle.load(f)
    
    print("=" * 60)
    print("Cross-linguistic Topological Invariance Analysis")
    print("=" * 60)
    
    summary_rows = []
    
    for layer_idx in LAYERS:
        print(f"\n--- Layer {layer_idx} ---")
        
        # Compute distances
        cross_lang_df = compute_cross_language_distances(topology_results, layer_idx)
        cross_phenom_df = compute_cross_phenomenon_distances(topology_results, layer_idx)
        
        if cross_lang_df.empty or cross_phenom_df.empty:
            print("  Not enough data")
            continue
        
        # Summary statistics
        print(f"  Same phenomenon, cross-language:")
        print(f"    N = {len(cross_lang_df)}, mean dist = {cross_lang_df['distance'].mean():.4f}")
        print(f"  Cross phenomenon, same language:")
        print(f"    N = {len(cross_phenom_df)}, mean dist = {cross_phenom_df['distance'].mean():.4f}")
        
        # Statistical test
        stat, pval, effect = test_invariance(cross_lang_df, cross_phenom_df)
        if pval is not None:
            print(f"  Mann-Whitney U: p = {pval:.4f}, effect = {effect:.4f}")
            if pval < 0.05:
                print("  => Topological signatures are MORE SIMILAR across languages")
                print("     for the SAME phenomenon (supports invariance)")
            else:
                print("  => No significant difference (no evidence for invariance)")
        
        summary_rows.append({
            "layer": layer_idx,
            "n_cross_lang": len(cross_lang_df),
            "mean_cross_lang": cross_lang_df["distance"].mean(),
            "n_cross_phenom": len(cross_phenom_df),
            "mean_cross_phenom": cross_phenom_df["distance"].mean(),
            "pval": pval,
            "effect": effect,
        })
        
        # Per-phenomenon breakdown
        print("\n  Per-phenomenon (cross-lang mean distance):")
        for phenomenon, group in cross_lang_df.groupby("phenomenon"):
            print(f"    {phenomenon}: {group['distance'].mean():.4f}")
    
    # Save summary
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(RESULTS_DIR, "invariance_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
