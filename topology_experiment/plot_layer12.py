"""
Focused visualization of Layer 12 topological signatures.
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations

from config import RESULTS_DIR

# Style
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11

LANG_COLORS = {
    'eng': '#4C72B0',   # blue
    'tur': '#DD8452',   # orange
    'fin': '#55A868',   # green
    'rus': '#C44E52',   # red
    'sme': '#8172B3',   # purple
}

LANG_NAMES = {
    'eng': 'English',
    'tur': 'Turkish',
    'fin': 'Finnish',
    'rus': 'Russian',
    'sme': 'N. Sami',
}


def main():
    # Load topology results
    topo_path = os.path.join(RESULTS_DIR, "topology.pkl")
    with open(topo_path, "rb") as f:
        topology_results = pickle.load(f)
    
    layer_idx = 12
    available_langs = list(topology_results.keys())
    
    # Get phenomena available in at least 2 languages
    phenom_counts = {}
    for lang, data in topology_results.items():
        for p in data.keys():
            if layer_idx in data[p]:
                phenom_counts[p] = phenom_counts.get(p, 0) + 1
    phenomena = [p for p, c in phenom_counts.items() if c >= 2]
    phenomena = sorted(phenomena)
    
    print(f"Layer: {layer_idx}")
    print(f"Languages: {available_langs}")
    print(f"Phenomena (shared): {phenomena}")
    
    # ========== Figure: Layer 12 Focus ==========
    fig = plt.figure(figsize=(14, 10))
    
    # Top row: Persistence diagrams per phenomenon
    ax1 = fig.add_subplot(2, 2, 1)
    ax2 = fig.add_subplot(2, 2, 2)
    
    for ax, phenomenon in zip([ax1, ax2], phenomena[:2]):
        ax.set_title(f'{phenomenon} — Layer 12', fontsize=13, fontweight='bold')
        
        for lang in available_langs:
            if phenomenon not in topology_results[lang]:
                continue
            if layer_idx not in topology_results[lang][phenomenon]:
                continue
            
            data = topology_results[lang][phenomenon][layer_idx]
            dgms_good = data.get('dgms_good', [])
            dgm_h1 = dgms_good[1] if len(dgms_good) > 1 else np.array([]).reshape(0, 2)
            dgm_finite = dgm_h1[np.isfinite(dgm_h1[:, 1])] if len(dgm_h1) > 0 else dgm_h1
            
            if len(dgm_finite) > 0:
                ax.scatter(dgm_finite[:, 0], dgm_finite[:, 1], 
                          c=LANG_COLORS.get(lang, 'gray'), s=50, alpha=0.6,
                          label=LANG_NAMES.get(lang, lang), edgecolors='white', linewidth=0.5)
        
        # Diagonal
        lims = [ax.get_xlim(), ax.get_ylim()]
        max_lim = max(lims[0][1], lims[1][1])
        ax.plot([0, max_lim], [0, max_lim], 'k--', alpha=0.3, linewidth=1)
        ax.set_xlabel('Birth', fontsize=11)
        ax.set_ylabel('Death', fontsize=11)
        ax.legend(loc='lower right', fontsize=9)
    
    # Bottom left: Persistence image comparison
    ax3 = fig.add_subplot(2, 2, 3)
    
    # Stack persistence images for visual comparison
    n_langs = len(available_langs)
    n_phenom = len(phenomena)
    
    pimgs = []
    labels = []
    for lang in available_langs:
        for phenomenon in phenomena:
            if phenomenon not in topology_results[lang]:
                continue
            if layer_idx not in topology_results[lang][phenomenon]:
                continue
            pimg = topology_results[lang][phenomenon][layer_idx].get('pimg_good_h1')
            if pimg is not None:
                pimgs.append(pimg.flatten())
                labels.append(f"{LANG_NAMES.get(lang, lang)}\n{phenomenon}")
    
    if pimgs:
        pimg_matrix = np.stack(pimgs)
        im = ax3.imshow(pimg_matrix, aspect='auto', cmap='viridis')
        ax3.set_yticks(range(len(labels)))
        ax3.set_yticklabels(labels, fontsize=8)
        ax3.set_xlabel('Persistence Image Features', fontsize=11)
        ax3.set_title('Persistence Images (Layer 12)', fontsize=13, fontweight='bold')
        plt.colorbar(im, ax=ax3, shrink=0.8)
    
    # Bottom right: Distance matrix
    ax4 = fig.add_subplot(2, 2, 4)
    
    # Compute pairwise distances between all (lang, phenomenon) pairs
    keys = []
    for lang in available_langs:
        for phenomenon in phenomena:
            if phenomenon in topology_results[lang] and layer_idx in topology_results[lang][phenomenon]:
                keys.append((lang, phenomenon))
    
    n = len(keys)
    dist_matrix = np.zeros((n, n))
    
    for i, (lang1, p1) in enumerate(keys):
        for j, (lang2, p2) in enumerate(keys):
            pimg1 = topology_results[lang1][p1][layer_idx].get('pimg_good_h1')
            pimg2 = topology_results[lang2][p2][layer_idx].get('pimg_good_h1')
            if pimg1 is not None and pimg2 is not None:
                dist_matrix[i, j] = np.linalg.norm(pimg1.flatten() - pimg2.flatten())
    
    im = ax4.imshow(dist_matrix, cmap='RdYlBu_r')
    ax4.set_xticks(range(n))
    ax4.set_yticks(range(n))
    tick_labels = [f"{LANG_NAMES.get(l, l)[:3]}-{p}" for l, p in keys]
    ax4.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=8)
    ax4.set_yticklabels(tick_labels, fontsize=8)
    ax4.set_title('Pairwise Distances (Layer 12)', fontsize=13, fontweight='bold')
    plt.colorbar(im, ax=ax4, shrink=0.8)
    
    # Highlight same-phenomenon blocks with hatching patterns
    from matplotlib.patches import Patch
    for i, (lang1, p1) in enumerate(keys):
        for j, (lang2, p2) in enumerate(keys):
            if p1 == p2 and lang1 != lang2:
                ax4.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, 
                             fill=False, edgecolor='white', linewidth=1.5,
                             hatch='///'))
    
    # Add legend for the hatching
    legend_patch = Patch(facecolor='lightgray', edgecolor='white', hatch='///',
                        label='Same phenomenon\n(cross-language)')
    ax4.legend(handles=[legend_patch], loc='upper left', fontsize=8, 
               framealpha=0.9, facecolor='white')
    
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, 'layer12_focus.png'), dpi=150, bbox_inches='tight')
    print(f"\nSaved: {os.path.join(RESULTS_DIR, 'layer12_focus.png')}")
    
    # ========== Print statistics ==========
    print("\n" + "="*60)
    print("Layer 12 Statistics")
    print("="*60)
    
    # Same phenomenon, cross-language distances
    same_phenom_dists = []
    diff_phenom_dists = []
    
    for i, (lang1, p1) in enumerate(keys):
        for j, (lang2, p2) in enumerate(keys):
            if i >= j:
                continue
            d = dist_matrix[i, j]
            if p1 == p2:
                same_phenom_dists.append((f"{lang1}-{lang2}", p1, d))
            elif lang1 == lang2:
                diff_phenom_dists.append((lang1, f"{p1}-{p2}", d))
    
    print("\nSame phenomenon, cross-language (green boxes):")
    for lang_pair, p, d in sorted(same_phenom_dists, key=lambda x: x[2]):
        print(f"  {lang_pair:12} {p:6} dist={d:.4f}")
    
    print(f"\n  Mean: {np.mean([x[2] for x in same_phenom_dists]):.4f}")
    
    print("\nDifferent phenomenon, same language:")
    for lang, phenom_pair, d in sorted(diff_phenom_dists, key=lambda x: x[2]):
        print(f"  {lang:12} {phenom_pair:12} dist={d:.4f}")
    
    print(f"\n  Mean: {np.mean([x[2] for x in diff_phenom_dists]):.4f}")
    
    plt.show()


if __name__ == "__main__":
    main()
