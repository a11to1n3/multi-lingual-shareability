"""
Create comprehensive plots for model benchmark results.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from config import RESULTS_DIR

# Style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

# Color scheme
MONO_COLOR = '#2E86AB'  # Blue for monolingual
MULTI_COLOR = '#A23B72'  # Purple for multilingual
BLOOM_COLOR = '#F18F01'  # Orange for Bloom models


def categorize_model(model_name):
    """Categorize model as monolingual or multilingual."""
    if 'bloom' in model_name.lower() or 'mGPT' in model_name or 'xglm' in model_name:
        return 'Multilingual'
    return 'Monolingual'


def get_model_size_category(model_name):
    """Get size category for model."""
    if 'distil' in model_name.lower() or '125M' in model_name:
        return 'Small'
    elif 'medium' in model_name.lower() or '560m' in model_name.lower():
        return 'Medium'
    elif 'large' in model_name.lower() or '1b1' in model_name.lower() or '1b7' in model_name.lower():
        return 'Large'
    elif '1.7B' in model_name or '3b' in model_name.lower():
        return 'XL'
    else:
        return 'Medium'


def plot_accuracy_vs_transfer(df):
    """Plot accuracy vs transfer score with model categories."""
    fig, ax = plt.subplots(figsize=(10, 7))
    
    for idx, row in df.iterrows():
        model = row['Model']
        acc = float(row['Avg Accuracy'])
        transfer = float(row['Avg Transfer Score'])
        category = categorize_model(model)
        
        color = MULTI_COLOR if category == 'Multilingual' else MONO_COLOR
        marker = 'o' if category == 'Multilingual' else 's'
        size = 150 if 'bloom' in model.lower() else 100
        
        ax.scatter(transfer, acc, c=color, marker=marker, s=size, 
                  alpha=0.7, edgecolors='black', linewidth=1.5, zorder=3)
        
        # Add model label
        label = model.split('/')[-1] if '/' in model else model
        # Shorten long names
        if len(label) > 15:
            label = label.replace('gpt2-', 'gpt2-').replace('bigscience/', '').replace('EleutherAI/', '')
        ax.annotate(label, (transfer, acc), 
                   xytext=(5, 5), textcoords='offset points', 
                   fontsize=8, alpha=0.8)
    
    ax.set_xlabel('Transfer Score (lower is better)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance: Accuracy vs Topological Transfer Score', 
                fontsize=14, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Legend
    mono_patch = mpatches.Patch(color=MONO_COLOR, label='Monolingual')
    multi_patch = mpatches.Patch(color=MULTI_COLOR, label='Multilingual')
    ax.legend(handles=[mono_patch, multi_patch], loc='lower right', fontsize=10)
    
    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, 'benchmark_accuracy_vs_transfer.png')
    plt.savefig(output_path, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_model_comparison(df):
    """Create bar charts comparing models."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Sort by accuracy
    df_sorted = df.sort_values('Avg Accuracy', ascending=True)
    models = df_sorted['Model'].values
    accs = [float(x) for x in df_sorted['Avg Accuracy']]
    transfers = [float(x) for x in df_sorted['Avg Transfer Score']]
    colors = [MULTI_COLOR if categorize_model(m) == 'Multilingual' else MONO_COLOR 
              for m in models]
    
    # Accuracy bars
    y_pos = np.arange(len(models))
    bars1 = ax1.barh(y_pos, accs, color=colors, alpha=0.7, edgecolor='black', linewidth=1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([m.split('/')[-1] if '/' in m else m for m in models], fontsize=9)
    ax1.set_xlabel('Accuracy', fontsize=12, fontweight='bold')
    ax1.set_title('Model Accuracy Comparison', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='x', linestyle='--')
    ax1.set_xlim([0.6, 0.95])
    
    # Add value labels
    for i, (bar, acc) in enumerate(zip(bars1, accs)):
        ax1.text(acc + 0.005, bar.get_y() + bar.get_height()/2, 
                f'{acc:.3f}', va='center', fontsize=8)
    
    # Transfer score bars (inverted - lower is better)
    bars2 = ax2.barh(y_pos, transfers, color=colors, alpha=0.7, edgecolor='black', linewidth=1)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([m.split('/')[-1] if '/' in m else m for m in models], fontsize=9)
    ax2.set_xlabel('Transfer Score (lower is better)', fontsize=12, fontweight='bold')
    ax2.set_title('Topological Transfer Score Comparison', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='x', linestyle='--')
    ax2.set_xlim([0, max(transfers) * 1.1])
    
    # Add value labels
    for i, (bar, tr) in enumerate(zip(bars2, transfers)):
        ax2.text(tr + max(transfers) * 0.02, bar.get_y() + bar.get_height()/2, 
                f'{tr:.4f}', va='center', fontsize=8)
    
    # Legend
    mono_patch = mpatches.Patch(color=MONO_COLOR, label='Monolingual')
    multi_patch = mpatches.Patch(color=MULTI_COLOR, label='Multilingual')
    ax1.legend(handles=[mono_patch, multi_patch], loc='lower right', fontsize=9)
    
    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, 'benchmark_model_comparison.png')
    plt.savefig(output_path, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_best_layers(df):
    """Plot best layer analysis."""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    models = df['Model'].values
    num_layers = [int(x) for x in df['Layers'].values]
    best_layers = [int(x) for x in df['Best Layer'].values]
    colors = [MULTI_COLOR if categorize_model(m) == 'Multilingual' else MONO_COLOR 
              for m in models]
    
    # Normalize best layer to percentage of total layers
    best_layer_pct = [best / total * 100 for best, total in zip(best_layers, num_layers)]
    
    # Sort by best layer percentage
    sorted_idx = np.argsort(best_layer_pct)
    models_sorted = [models[i] for i in sorted_idx]
    best_layer_pct_sorted = [best_layer_pct[i] for i in sorted_idx]
    colors_sorted = [colors[i] for i in sorted_idx]
    num_layers_sorted = [num_layers[i] for i in sorted_idx]
    best_layers_sorted = [best_layers[i] for i in sorted_idx]
    
    y_pos = np.arange(len(models_sorted))
    bars = ax.barh(y_pos, best_layer_pct_sorted, color=colors_sorted, 
                   alpha=0.7, edgecolor='black', linewidth=1)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels([m.split('/')[-1] if '/' in m else m for m in models_sorted], fontsize=9)
    ax.set_xlabel('Best Layer (% of Total Layers)', fontsize=12, fontweight='bold')
    ax.set_title('Optimal Layer for Transfer Score (as % of Total Layers)', 
                fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')
    
    # Add annotations with actual layer numbers
    for i, (bar, pct, best, total) in enumerate(zip(bars, best_layer_pct_sorted, 
                                                     best_layers_sorted, num_layers_sorted)):
        ax.text(pct + 1, bar.get_y() + bar.get_height()/2, 
               f'Layer {best}/{total}', va='center', fontsize=8)
    
    # Legend
    mono_patch = mpatches.Patch(color=MONO_COLOR, label='Monolingual')
    multi_patch = mpatches.Patch(color=MULTI_COLOR, label='Multilingual')
    ax.legend(handles=[mono_patch, multi_patch], loc='lower right', fontsize=9)
    
    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, 'benchmark_best_layers.png')
    plt.savefig(output_path, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_category_comparison(df):
    """Compare monolingual vs multilingual models."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Categorize
    df['Category'] = df['Model'].apply(categorize_model)
    mono_df = df[df['Category'] == 'Monolingual']
    multi_df = df[df['Category'] == 'Multilingual']
    
    # Accuracy comparison
    mono_accs = [float(x) for x in mono_df['Avg Accuracy']]
    multi_accs = [float(x) for x in multi_df['Avg Accuracy']]
    
    bp1 = ax1.boxplot([mono_accs, multi_accs], tick_labels=['Monolingual', 'Multilingual'],
                      patch_artist=True, widths=0.6)
    bp1['boxes'][0].set_facecolor(MONO_COLOR)
    bp1['boxes'][1].set_facecolor(MULTI_COLOR)
    bp1['boxes'][0].set_alpha(0.7)
    bp1['boxes'][1].set_alpha(0.7)
    
    # Add individual points
    for i, (accs, color) in enumerate([(mono_accs, MONO_COLOR), (multi_accs, MULTI_COLOR)]):
        x = np.random.normal(i+1, 0.04, size=len(accs))
        ax1.scatter(x, accs, c=color, s=50, alpha=0.6, zorder=3)
    
    ax1.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax1.set_title('Accuracy: Monolingual vs Multilingual', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax1.set_ylim([0.6, 0.95])
    
    # Transfer score comparison
    mono_transfers = [float(x) for x in mono_df['Avg Transfer Score']]
    multi_transfers = [float(x) for x in multi_df['Avg Transfer Score']]
    
    bp2 = ax2.boxplot([mono_transfers, multi_transfers], tick_labels=['Monolingual', 'Multilingual'],
                      patch_artist=True, widths=0.6)
    bp2['boxes'][0].set_facecolor(MONO_COLOR)
    bp2['boxes'][1].set_facecolor(MULTI_COLOR)
    bp2['boxes'][0].set_alpha(0.7)
    bp2['boxes'][1].set_alpha(0.7)
    
    # Add individual points
    for i, (transfers, color) in enumerate([(mono_transfers, MONO_COLOR), (multi_transfers, MULTI_COLOR)]):
        x = np.random.normal(i+1, 0.04, size=len(transfers))
        ax2.scatter(x, transfers, c=color, s=50, alpha=0.6, zorder=3)
    
    ax2.set_ylabel('Transfer Score (lower is better)', fontsize=12, fontweight='bold')
    ax2.set_title('Transfer Score: Monolingual vs Multilingual', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Add statistics
    mono_acc_mean = np.mean(mono_accs)
    multi_acc_mean = np.mean(multi_accs)
    mono_transfer_mean = np.mean(mono_transfers)
    multi_transfer_mean = np.mean(multi_transfers)
    
    ax1.text(0.02, 0.98, f'Monolingual mean: {mono_acc_mean:.3f}\nMultilingual mean: {multi_acc_mean:.3f}',
            transform=ax1.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax2.text(0.02, 0.98, f'Monolingual mean: {mono_transfer_mean:.4f}\nMultilingual mean: {multi_transfer_mean:.4f}',
            transform=ax2.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    output_path = os.path.join(RESULTS_DIR, 'benchmark_category_comparison.png')
    plt.savefig(output_path, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def plot_summary_dashboard(df):
    """Create a comprehensive dashboard with all metrics."""
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    models = df['Model'].values
    accs = [float(x) for x in df['Avg Accuracy']]
    transfers = [float(x) for x in df['Avg Transfer Score']]
    best_layers = [int(x) for x in df['Best Layer']]
    num_layers = [int(x) for x in df['Layers']]
    colors = [MULTI_COLOR if categorize_model(m) == 'Multilingual' else MONO_COLOR 
              for m in models]
    
    # 1. Accuracy vs Transfer (scatter)
    ax1 = fig.add_subplot(gs[0, :2])
    for i, (model, acc, transfer, color) in enumerate(zip(models, accs, transfers, colors)):
        marker = 'o' if categorize_model(model) == 'Multilingual' else 's'
        ax1.scatter(transfer, acc, c=color, marker=marker, s=150, 
                   alpha=0.7, edgecolors='black', linewidth=1.5, zorder=3)
    ax1.set_xlabel('Transfer Score (lower is better)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
    ax1.set_title('Accuracy vs Transfer Score', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. Accuracy ranking
    ax2 = fig.add_subplot(gs[0, 2])
    df_acc_sorted = df.sort_values('Avg Accuracy', ascending=True)
    y_pos = np.arange(len(df_acc_sorted))
    bars = ax2.barh(y_pos, [float(x) for x in df_acc_sorted['Avg Accuracy']],
                    color=[MULTI_COLOR if categorize_model(m) == 'Multilingual' else MONO_COLOR 
                           for m in df_acc_sorted['Model']], alpha=0.7)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([m.split('/')[-1][:15] if '/' in m else m[:15] 
                        for m in df_acc_sorted['Model']], fontsize=7)
    ax2.set_xlabel('Accuracy', fontsize=9)
    ax2.set_title('Accuracy Ranking', fontsize=10, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='x')
    
    # 3. Transfer score ranking
    ax3 = fig.add_subplot(gs[1, 0])
    df_transfer_sorted = df.sort_values('Avg Transfer Score', ascending=False)
    y_pos = np.arange(len(df_transfer_sorted))
    bars = ax3.barh(y_pos, [float(x) for x in df_transfer_sorted['Avg Transfer Score']],
                    color=[MULTI_COLOR if categorize_model(m) == 'Multilingual' else MONO_COLOR 
                           for m in df_transfer_sorted['Model']], alpha=0.7)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([m.split('/')[-1][:15] if '/' in m else m[:15] 
                        for m in df_transfer_sorted['Model']], fontsize=7)
    ax3.set_xlabel('Transfer Score', fontsize=9)
    ax3.set_title('Transfer Score Ranking', fontsize=10, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='x')
    
    # 4. Best layer analysis
    ax4 = fig.add_subplot(gs[1, 1])
    best_layer_pct = [best / total * 100 for best, total in zip(best_layers, num_layers)]
    bars = ax4.barh(range(len(models)), best_layer_pct, color=colors, alpha=0.7)
    ax4.set_yticks(range(len(models)))
    ax4.set_yticklabels([m.split('/')[-1][:15] if '/' in m else m[:15] for m in models], fontsize=7)
    ax4.set_xlabel('Best Layer (%)', fontsize=9)
    ax4.set_title('Optimal Layer Position', fontsize=10, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='x')
    
    # 5. Category comparison (accuracy)
    ax5 = fig.add_subplot(gs[1, 2])
    df['Category'] = df['Model'].apply(categorize_model)
    mono_accs = [float(x) for x in df[df['Category'] == 'Monolingual']['Avg Accuracy']]
    multi_accs = [float(x) for x in df[df['Category'] == 'Multilingual']['Avg Accuracy']]
    bp = ax5.boxplot([mono_accs, multi_accs], tick_labels=['Mono', 'Multi'],
                     patch_artist=True, widths=0.6)
    bp['boxes'][0].set_facecolor(MONO_COLOR)
    bp['boxes'][1].set_facecolor(MULTI_COLOR)
    bp['boxes'][0].set_alpha(0.7)
    bp['boxes'][1].set_alpha(0.7)
    ax5.set_ylabel('Accuracy', fontsize=9)
    ax5.set_title('Accuracy by Category', fontsize=10, fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. Category comparison (transfer)
    ax6 = fig.add_subplot(gs[2, 0])
    mono_transfers = [float(x) for x in df[df['Category'] == 'Monolingual']['Avg Transfer Score']]
    multi_transfers = [float(x) for x in df[df['Category'] == 'Multilingual']['Avg Transfer Score']]
    bp = ax6.boxplot([mono_transfers, multi_transfers], tick_labels=['Mono', 'Multi'],
                     patch_artist=True, widths=0.6)
    bp['boxes'][0].set_facecolor(MONO_COLOR)
    bp['boxes'][1].set_facecolor(MULTI_COLOR)
    bp['boxes'][0].set_alpha(0.7)
    bp['boxes'][1].set_alpha(0.7)
    ax6.set_ylabel('Transfer Score', fontsize=9)
    ax6.set_title('Transfer Score by Category', fontsize=10, fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='y')
    
    # 7. Model size vs performance
    ax7 = fig.add_subplot(gs[2, 1:])
    df['Size'] = df['Model'].apply(get_model_size_category)
    size_order = ['Small', 'Medium', 'Large', 'XL']
    size_colors = {'Small': '#FF6B6B', 'Medium': '#4ECDC4', 'Large': '#45B7D1', 'XL': '#96CEB4'}
    
    for size in size_order:
        size_df = df[df['Size'] == size]
        if len(size_df) > 0:
            x = [float(x) for x in size_df['Avg Transfer Score']]
            y = [float(x) for x in size_df['Avg Accuracy']]
            ax7.scatter(x, y, label=size, s=200, alpha=0.7, 
                       c=size_colors.get(size, 'gray'), edgecolors='black', linewidth=1.5)
    
    ax7.set_xlabel('Transfer Score (lower is better)', fontsize=11, fontweight='bold')
    ax7.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
    ax7.set_title('Performance by Model Size', fontsize=12, fontweight='bold')
    ax7.legend(fontsize=9)
    ax7.grid(True, alpha=0.3)
    
    fig.suptitle('Model Benchmark Dashboard: Accuracy & Topological Transfer Scores', 
                fontsize=16, fontweight='bold', y=0.995)
    
    output_path = os.path.join(RESULTS_DIR, 'benchmark_dashboard.png')
    plt.savefig(output_path, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def main():
    """Generate all benchmark plots."""
    print("Loading benchmark results...")
    df_path = os.path.join(RESULTS_DIR, "model_benchmark.csv")
    
    if not os.path.exists(df_path):
        print(f"Error: {df_path} not found!")
        return
    
    df = pd.read_csv(df_path)
    print(f"Loaded {len(df)} models")
    print("\nGenerating plots...")
    
    # Generate all plots
    plot_accuracy_vs_transfer(df)
    plot_model_comparison(df)
    plot_best_layers(df)
    plot_category_comparison(df)
    plot_summary_dashboard(df)
    
    print("\n" + "="*60)
    print("All plots generated successfully!")
    print("="*60)
    print(f"\nPlots saved to: {RESULTS_DIR}")
    print("\nGenerated files:")
    print("  - benchmark_accuracy_vs_transfer.png")
    print("  - benchmark_model_comparison.png")
    print("  - benchmark_best_layers.png")
    print("  - benchmark_category_comparison.png")
    print("  - benchmark_dashboard.png")


if __name__ == "__main__":
    main()
