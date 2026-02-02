"""
Quick benchmark using existing results + compute transfer scores.
"""

import os
import pickle
import numpy as np
import pandas as pd
from itertools import combinations

from config import RESULTS_DIR, PHENOMENA

def compute_transfer_score_from_topology(topology_results, layer_idx=12):
    """Compute transfer score from existing topology results."""
    languages = list(topology_results.keys())
    transfer_scores = {}
    
    for phenomenon in PHENOMENA:
        lang_pairs = []
        for lang1, lang2 in combinations(languages, 2):
            if phenomenon in topology_results[lang1] and phenomenon in topology_results[lang2]:
                if layer_idx in topology_results[lang1][phenomenon] and layer_idx in topology_results[lang2][phenomenon]:
                    pimg1 = topology_results[lang1][phenomenon][layer_idx].get('pimg_good_h1')
                    pimg2 = topology_results[lang2][phenomenon][layer_idx].get('pimg_good_h1')
                    if pimg1 is not None and pimg2 is not None:
                        dist = np.linalg.norm(pimg1.flatten() - pimg2.flatten())
                        lang_pairs.append(dist)
        
        if lang_pairs:
            transfer_scores[phenomenon] = np.mean(lang_pairs)
        else:
            transfer_scores[phenomenon] = np.nan
    
    return transfer_scores


def main():
    # Load existing topology results
    topo_path = os.path.join(RESULTS_DIR, "topology.pkl")
    if not os.path.exists(topo_path):
        print(f"Topology results not found at {topo_path}")
        print("Please run compute_topology.py first")
        return
    
    with open(topo_path, "rb") as f:
        topology_results = pickle.load(f)
    
    # Compute transfer scores
    transfer_scores = compute_transfer_score_from_topology(topology_results, layer_idx=12)
    
    print("\n" + "="*60)
    print("TRANSFER SCORES (Layer 12)")
    print("="*60)
    print(f"\nModel: bloom-560m (from existing results)")
    print("\nTransfer Scores (mean cross-language distance):")
    for phenom, score in transfer_scores.items():
        if not np.isnan(score):
            print(f"  {phenom}: {score:.4f}")
    
    avg_transfer = np.mean([v for v in transfer_scores.values() if not np.isnan(v)])
    print(f"\nAverage Transfer Score: {avg_transfer:.4f}")
    print("\n(Lower = better cross-linguistic generalization)")
    
    # Save
    output_path = os.path.join(RESULTS_DIR, "transfer_scores.csv")
    df = pd.DataFrame([{
        "model": "bloom-560m",
        "layer": 12,
        **{f"transfer_{p}": transfer_scores.get(p, np.nan) for p in PHENOMENA},
        "avg_transfer": avg_transfer,
    }])
    df.to_csv(output_path, index=False)
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
