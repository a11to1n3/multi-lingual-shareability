"""
Analyze transfer scores across all layers to find the best layer for invariance.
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


def analyze_model_layers(model_name, detailed_results):
    """Analyze all layers for a model."""
    # Load detailed results
    if model_name not in [r['model'] for r in detailed_results]:
        return None
    
    model_result = [r for r in detailed_results if r['model'] == model_name][0]
    
    # We need to load the topology results - but they're not in detailed_results
    # Let me check what we have in the benchmark detailed results
    print(f"\nAnalyzing {model_name}...")
    print(f"  Available data: {list(model_result.keys())}")
    
    # Actually, we need to recompute from representations or load from a saved file
    # For now, let's check if we can load from the benchmark detailed results
    return None


def main():
    # Load detailed benchmark results
    detailed_path = os.path.join(RESULTS_DIR, "model_benchmark_detailed.pkl")
    if not os.path.exists(detailed_path):
        print(f"Detailed results not found at {detailed_path}")
        return
    
    with open(detailed_path, "rb") as f:
        detailed_results = pickle.load(f)
    
    print(f"Loaded {len(detailed_results)} model results")
    
    # For each model, we need to check what layers were computed
    # The issue is that the detailed results might not have all layer data
    # Let's check what we actually saved
    
    for result in detailed_results:
        model_name = result['model']
        print(f"\n{model_name}:")
        print(f"  Keys: {list(result.keys())}")
        if 'topology_results' in result:
            # Check available layers
            lang = list(result['topology_results'].keys())[0]
            phenom = list(result['topology_results'][lang].keys())[0]
            layers = list(result['topology_results'][lang][phenom].keys())
            print(f"  Available layers: {layers}")
            
            # Compute transfer scores for each layer
            for layer in sorted(layers):
                transfer_scores = compute_transfer_score_for_layer(result['topology_results'], layer)
                avg_transfer = np.mean([v for v in transfer_scores.values() if not np.isnan(v)])
                print(f"    Layer {layer}: avg transfer = {avg_transfer:.4f}")
        else:
            print("  No topology_results in saved data")


if __name__ == "__main__":
    main()
