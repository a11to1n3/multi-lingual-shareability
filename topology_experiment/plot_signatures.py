"""
Visualize topological signatures across languages and phenomena.
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from config import RESULTS_DIR, LANGUAGES, PHENOMENA

# Style
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = plt.cm.tab10.colors


def plot_persistence_diagram(ax, dgm, title, color='blue'):
    """Plot a single persistence diagram."""
    if len(dgm) == 0:
        ax.text(0.5, 0.5, 'Empty', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title)
        return
    
    dgm_finite = dgm[np.isfinite(dgm[:, 1])]
    dgm_infinite = dgm[~np.isfinite(dgm[:, 1])]
    
    # Plot diagonal
    max_val = dgm_finite[:, 1].max() if len(dgm_finite) > 0 else 1
    ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1)
    
    # Plot finite points
    if len(dgm_finite) > 0:
        ax.scatter(dgm_finite[:, 0], dgm_finite[:, 1], c=color, s=30, alpha=0.6, edgecolors='white', linewidth=0.5)
    
    # Plot infinite points as triangles at top
    if len(dgm_infinite) > 0:
        ax.scatter(dgm_infinite[:, 0], [max_val * 0.95] * len(dgm_infinite), 
                   marker='^', c=color, s=50, alpha=0.8)
    
    ax.set_xlabel('Birth', fontsize=8)
    ax.set_ylabel('Death', fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)


def plot_persistence_image(ax, pimg, title):
    """Plot persistence image as heatmap."""
    im = ax.imshow(pimg, cmap='viridis', origin='lower', aspect='auto')
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('Birth', fontsize=8)
    ax.set_ylabel('Persistence', fontsize=8)
    ax.tick_params(labelsize=7)
    return im


def main():
    # Load topology results
    topo_path = os.path.join(RESULTS_DIR, "topology.pkl")
    with open(topo_path, "rb") as f:
        topology_results = pickle.load(f)
    
    # Get available languages and phenomena
    available_langs = list(topology_results.keys())
    available_phenomena = set()
    for lang_data in topology_results.values():
        available_phenomena.update(lang_data.keys())
    available_phenomena = sorted(available_phenomena)
    
    # Use middle layer
    layer_idx = list(list(topology_results.values())[0].values())[0].keys()
    layer_idx = sorted(layer_idx)[len(layer_idx) // 2]  # middle layer
    
    print(f"Plotting layer {layer_idx}")
    print(f"Languages: {available_langs}")
    print(f"Phenomena: {available_phenomena}")
    
    # ========== Figure 1: Persistence Diagrams (H1) ==========
    fig1, axes1 = plt.subplots(len(available_langs), len(available_phenomena) * 2, 
                                figsize=(4 * len(available_phenomena), 2.5 * len(available_langs)))
    fig1.suptitle(f'H1 Persistence Diagrams (Layer {layer_idx})\nGrammatical vs Ungrammatical', fontsize=12, y=1.02)
    
    for i, lang in enumerate(available_langs):
        for j, phenomenon in enumerate(available_phenomena):
            if phenomenon not in topology_results[lang]:
                continue
            
            data = topology_results[lang][phenomenon].get(layer_idx, {})
            if not data:
                continue
            
            dgms_good = data.get('dgms_good', [])
            dgms_bad = data.get('dgms_bad', [])
            
            # H1 diagrams
            dgm_good_h1 = dgms_good[1] if len(dgms_good) > 1 else np.array([]).reshape(0, 2)
            dgm_bad_h1 = dgms_bad[1] if len(dgms_bad) > 1 else np.array([]).reshape(0, 2)
            
            ax_good = axes1[i, j * 2] if len(available_langs) > 1 else axes1[j * 2]
            ax_bad = axes1[i, j * 2 + 1] if len(available_langs) > 1 else axes1[j * 2 + 1]
            
            plot_persistence_diagram(ax_good, dgm_good_h1, f'{lang} {phenomenon}\nGrammatical', color=COLORS[0])
            plot_persistence_diagram(ax_bad, dgm_bad_h1, f'{lang} {phenomenon}\nUngrammatical', color=COLORS[1])
    
    fig1.tight_layout()
    fig1.savefig(os.path.join(RESULTS_DIR, 'persistence_diagrams.png'), dpi=150, bbox_inches='tight')
    print(f"Saved: {os.path.join(RESULTS_DIR, 'persistence_diagrams.png')}")
    
    # ========== Figure 2: Persistence Images (H1) ==========
    fig2, axes2 = plt.subplots(len(available_langs), len(available_phenomena), 
                                figsize=(3.5 * len(available_phenomena), 3 * len(available_langs)))
    fig2.suptitle(f'H1 Persistence Images - Grammatical (Layer {layer_idx})', fontsize=12, y=1.02)
    
    for i, lang in enumerate(available_langs):
        for j, phenomenon in enumerate(available_phenomena):
            if phenomenon not in topology_results[lang]:
                ax = axes2[i, j] if len(available_langs) > 1 else axes2[j]
                ax.axis('off')
                continue
            
            data = topology_results[lang][phenomenon].get(layer_idx, {})
            if not data:
                continue
            
            pimg = data.get('pimg_good_h1', np.zeros((10, 10)))
            ax = axes2[i, j] if len(available_langs) > 1 else axes2[j]
            plot_persistence_image(ax, pimg, f'{lang} - {phenomenon}')
    
    fig2.tight_layout()
    fig2.savefig(os.path.join(RESULTS_DIR, 'persistence_images.png'), dpi=150, bbox_inches='tight')
    print(f"Saved: {os.path.join(RESULTS_DIR, 'persistence_images.png')}")
    
    # ========== Figure 3: Cross-language comparison per phenomenon ==========
    fig3, axes3 = plt.subplots(1, len(available_phenomena), figsize=(5 * len(available_phenomena), 4))
    if len(available_phenomena) == 1:
        axes3 = [axes3]
    fig3.suptitle(f'Cross-linguistic H1 Comparison (Layer {layer_idx})', fontsize=12, y=1.02)
    
    for j, phenomenon in enumerate(available_phenomena):
        ax = axes3[j]
        for i, lang in enumerate(available_langs):
            if phenomenon not in topology_results[lang]:
                continue
            
            data = topology_results[lang][phenomenon].get(layer_idx, {})
            if not data:
                continue
            
            dgms_good = data.get('dgms_good', [])
            dgm_h1 = dgms_good[1] if len(dgms_good) > 1 else np.array([]).reshape(0, 2)
            dgm_finite = dgm_h1[np.isfinite(dgm_h1[:, 1])] if len(dgm_h1) > 0 else dgm_h1
            
            if len(dgm_finite) > 0:
                ax.scatter(dgm_finite[:, 0], dgm_finite[:, 1], 
                          c=[COLORS[i % len(COLORS)]], s=40, alpha=0.6, 
                          label=lang, edgecolors='white', linewidth=0.5)
        
        # Diagonal
        ax.plot([0, ax.get_xlim()[1]], [0, ax.get_xlim()[1]], 'k--', alpha=0.3)
        ax.set_xlabel('Birth')
        ax.set_ylabel('Death')
        ax.set_title(f'{phenomenon}')
        ax.legend(loc='lower right', fontsize=8)
    
    fig3.tight_layout()
    fig3.savefig(os.path.join(RESULTS_DIR, 'cross_linguistic_comparison.png'), dpi=150, bbox_inches='tight')
    print(f"Saved: {os.path.join(RESULTS_DIR, 'cross_linguistic_comparison.png')}")
    
    # ========== Figure 4: Layer-wise comparison ==========
    layers = sorted(list(list(topology_results.values())[0].values())[0].keys())
    
    fig4, axes4 = plt.subplots(len(layers), len(available_phenomena), 
                                figsize=(4 * len(available_phenomena), 3 * len(layers)))
    fig4.suptitle('H1 Signatures Across Layers (Grammatical)', fontsize=12, y=1.02)
    
    for li, layer in enumerate(layers):
        for j, phenomenon in enumerate(available_phenomena):
            ax = axes4[li, j] if len(layers) > 1 else axes4[j]
            
            for i, lang in enumerate(available_langs):
                if phenomenon not in topology_results[lang]:
                    continue
                
                data = topology_results[lang][phenomenon].get(layer, {})
                if not data:
                    continue
                
                dgms_good = data.get('dgms_good', [])
                dgm_h1 = dgms_good[1] if len(dgms_good) > 1 else np.array([]).reshape(0, 2)
                dgm_finite = dgm_h1[np.isfinite(dgm_h1[:, 1])] if len(dgm_h1) > 0 else dgm_h1
                
                if len(dgm_finite) > 0:
                    ax.scatter(dgm_finite[:, 0], dgm_finite[:, 1], 
                              c=[COLORS[i % len(COLORS)]], s=30, alpha=0.5, 
                              label=lang if li == 0 and j == 0 else None)
            
            ax.plot([0, 0.5], [0, 0.5], 'k--', alpha=0.3)
            ax.set_title(f'Layer {layer} - {phenomenon}', fontsize=9)
            ax.tick_params(labelsize=7)
            
            if li == 0 and j == len(available_phenomena) - 1:
                ax.legend(loc='lower right', fontsize=7)
    
    fig4.tight_layout()
    fig4.savefig(os.path.join(RESULTS_DIR, 'layer_comparison.png'), dpi=150, bbox_inches='tight')
    print(f"Saved: {os.path.join(RESULTS_DIR, 'layer_comparison.png')}")
    
    plt.show()
    print("\nAll plots saved to:", RESULTS_DIR)


if __name__ == "__main__":
    main()
