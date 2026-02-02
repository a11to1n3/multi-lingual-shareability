"""
Verify that middle layers are best for transfer scores using existing bloom-560m data.
"""

import os
import pickle
import numpy as np
import pandas as pd
from itertools import combinations

from config import RESULTS_DIR, PHENOMENA


def compute_transfer_score_for_layer(topology_results, layer_idx):
    """Compute transfer score for a specific layer."""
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
    # Load existing topology results (from bloom-560m experiment)
    topo_path = os.path.join(RESULTS_DIR, "topology.pkl")
    if not os.path.exists(topo_path):
        print(f"Topology results not found at {topo_path}")
        return
    
    with open(topo_path, "rb") as f:
        topology_results = pickle.load(f)
    
    # Get available layers
    lang = list(topology_results.keys())[0]
    phenom = list(topology_results[lang].keys())[0]
    available_layers = sorted([k for k in topology_results[lang][phenom].keys() if isinstance(k, int)])
    
    print("="*60)
    print("Layer-wise Transfer Score Analysis (bloom-560m)")
    print("="*60)
    print(f"\nAvailable layers: {available_layers}")
    print("\nTransfer Scores (lower = better cross-linguistic generalization):")
    print("-" * 60)
    
    results = []
    for layer in available_layers:
        transfer_scores = compute_transfer_score_for_layer(topology_results, layer)
        avg_transfer = np.mean([v for v in transfer_scores.values() if not np.isnan(v)])
        
        # Get per-phenomenon scores
        sv_num = transfer_scores.get('SV-#', np.nan)
        sv_per = transfer_scores.get('SV-P', np.nan)
        
        results.append({
            'layer': layer,
            'avg_transfer': avg_transfer,
            'SV-#': sv_num,
            'SV-P': sv_per,
        })
        
        print(f"Layer {layer:3d}: avg={avg_transfer:.4f}  (SV-#={sv_num:.4f}, SV-P={sv_per:.4f})")
    
    # Find best layer
    best = min(results, key=lambda x: x['avg_transfer'])
    print(f"\n{'='*60}")
    print(f"BEST LAYER: {best['layer']} (avg transfer = {best['avg_transfer']:.4f})")
    print(f"{'='*60}")
    
    # Save results
    df = pd.DataFrame(results)
    output_path = os.path.join(RESULTS_DIR, "layer_analysis.csv")
    df.to_csv(output_path, index=False)
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
