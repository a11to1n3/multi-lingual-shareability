"""
Benchmark multiple models using topological transfer scores and accuracy.
"""

import os
import pickle
import numpy as np
import pandas as pd
from itertools import combinations
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from tqdm import tqdm

import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

from config import LANGUAGES, PHENOMENA, LAYERS, N_SAMPLES_PER_CONDITION, RANDOM_SEED, RESULTS_DIR
from extract_representations import extract_hidden_states, sample_pairs, load_model_and_tokenizer
from compute_topology import compute_persistence, persistence_to_image
from sklearn.decomposition import PCA
from scipy.stats import mannwhitneyu

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


def compute_accuracy(model, tokenizer, device, dataset, phenomenon, n_samples=200):
    """Compute accuracy for a model on a phenomenon."""
    good_sents, bad_sents = sample_pairs(dataset, phenomenon, n_samples)
    if len(good_sents) < 10:
        return np.nan
    
    correct = 0
    total = 0
    
    for good, bad in zip(good_sents, bad_sents):
        # Score both sentences
        good_tokens = tokenizer(good, return_tensors="pt", truncation=True, max_length=128)
        bad_tokens = tokenizer(bad, return_tensors="pt", truncation=True, max_length=128)
        
        good_tokens = {k: v.to(device) for k, v in good_tokens.items()}
        bad_tokens = {k: v.to(device) for k, v in bad_tokens.items()}
        
        with torch.no_grad():
            good_out = model(**good_tokens)
            bad_out = model(**bad_tokens)
        
        # Compute NLL
        shift_logits_good = good_out.logits[:, :-1, :]
        shift_labels_good = good_tokens["input_ids"][:, 1:]
        shift_logits_bad = bad_out.logits[:, :-1, :]
        shift_labels_bad = bad_tokens["input_ids"][:, 1:]
        
        good_nll = -torch.nn.functional.log_softmax(shift_logits_good, dim=-1).gather(
            -1, shift_labels_good.unsqueeze(-1)
        ).squeeze(-1).sum().item()
        
        bad_nll = -torch.nn.functional.log_softmax(shift_logits_bad, dim=-1).gather(
            -1, shift_labels_bad.unsqueeze(-1)
        ).squeeze(-1).sum().item()
        
        if good_nll < bad_nll:
            correct += 1
        total += 1
    
    return correct / total if total > 0 else np.nan


def compute_transfer_score(topology_results, layer_idx=12):
    """
    Compute transfer score: mean cross-language distance for same phenomenon.
    Also compute within-language different-phenomenon distances for comparison.
    """
    languages = list(topology_results.keys())
    transfer_scores = {}
    within_lang_dists = {}  # For validation
    
    for phenomenon in PHENOMENA:
        # Cross-language same-phenomenon distances
        lang_pairs = []
        for lang1, lang2 in combinations(languages, 2):
            if phenomenon in topology_results[lang1] and phenomenon in topology_results[lang2]:
                if layer_idx in topology_results[lang1][phenomenon] and layer_idx in topology_results[lang2][phenomenon]:
                    pimg1 = topology_results[lang1][phenomenon][layer_idx].get('pimg_good_h1')
                    pimg2 = topology_results[lang2][phenomenon][layer_idx].get('pimg_good_h1')
                    if pimg1 is not None and pimg2 is not None:
                        dist = np.linalg.norm(pimg1.flatten() - pimg2.flatten())
                        lang_pairs.append(dist)
        
        # Within-language different-phenomenon distances (for validation)
        within_pairs = []
        for lang in languages:
            if phenomenon in topology_results[lang]:
                for other_phenom in PHENOMENA:
                    if other_phenom != phenomenon and other_phenom in topology_results[lang]:
                        if (layer_idx in topology_results[lang][phenomenon] and 
                            layer_idx in topology_results[lang][other_phenom]):
                            pimg1 = topology_results[lang][phenomenon][layer_idx].get('pimg_good_h1')
                            pimg2 = topology_results[lang][other_phenom][layer_idx].get('pimg_good_h1')
                            if pimg1 is not None and pimg2 is not None:
                                dist = np.linalg.norm(pimg1.flatten() - pimg2.flatten())
                                within_pairs.append(dist)
        
        if lang_pairs:
            transfer_scores[phenomenon] = np.mean(lang_pairs)
            within_lang_dists[phenomenon] = np.mean(within_pairs) if within_pairs else np.nan
        else:
            transfer_scores[phenomenon] = np.nan
            within_lang_dists[phenomenon] = np.nan
    
    return transfer_scores, within_lang_dists


def layer_qualifies(topology_results, layer_idx, significance_threshold=0.05):
    """
    Check if a layer qualifies: cross-language same-phenomenon distances should be
    critically lower than within-language different-phenomenon distances.
    
    Returns: (qualifies, cross_lang_mean, within_lang_mean, p_value)
    """
    languages = list(topology_results.keys())
    cross_lang_dists = []  # Same phenomenon, different languages
    within_lang_dists = []  # Different phenomena, same language
    
    for phenomenon in PHENOMENA:
        # Cross-language same-phenomenon
        for lang1, lang2 in combinations(languages, 2):
            if (phenomenon in topology_results[lang1] and 
                phenomenon in topology_results[lang2]):
                if (layer_idx in topology_results[lang1][phenomenon] and 
                    layer_idx in topology_results[lang2][phenomenon]):
                    pimg1 = topology_results[lang1][phenomenon][layer_idx].get('pimg_good_h1')
                    pimg2 = topology_results[lang2][phenomenon][layer_idx].get('pimg_good_h1')
                    if pimg1 is not None and pimg2 is not None:
                        dist = np.linalg.norm(pimg1.flatten() - pimg2.flatten())
                        cross_lang_dists.append(dist)
        
        # Within-language different-phenomenon
        for lang in languages:
            if phenomenon in topology_results[lang]:
                for other_phenom in PHENOMENA:
                    if other_phenom != phenomenon and other_phenom in topology_results[lang]:
                        if (layer_idx in topology_results[lang][phenomenon] and 
                            layer_idx in topology_results[lang][other_phenom]):
                            pimg1 = topology_results[lang][phenomenon][layer_idx].get('pimg_good_h1')
                            pimg2 = topology_results[lang][other_phenom][layer_idx].get('pimg_good_h1')
                            if pimg1 is not None and pimg2 is not None:
                                dist = np.linalg.norm(pimg1.flatten() - pimg2.flatten())
                                within_lang_dists.append(dist)
    
    if len(cross_lang_dists) == 0 or len(within_lang_dists) == 0:
        return False, np.nan, np.nan, np.nan
    
    cross_mean = np.mean(cross_lang_dists)
    within_mean = np.mean(within_lang_dists)
    
    # Statistical test: Mann-Whitney U test (non-parametric)
    try:
        statistic, p_value = mannwhitneyu(
            cross_lang_dists, within_lang_dists, 
            alternative='less'  # Test if cross_lang < within_lang
        )
        qualifies = p_value < significance_threshold and cross_mean < within_mean
    except:
        # Fallback: simple comparison if test fails
        qualifies = cross_mean < within_mean
        p_value = np.nan
    
    return qualifies, cross_mean, within_mean, p_value


def benchmark_model(model_name):
    """
    Benchmark a single model with automatic layer verification.
    
    Pipeline:
    1. Load model and detect layer count
    2. Extract representations for multiple layers (last, middle, early)
    3. Compute topology (persistence diagrams) for all layers
    4. Compute transfer scores for ALL layers
    5. Automatically select the best layer (lowest transfer score)
    6. Return results using the best layer
    
    Returns dict with:
    - model: model name
    - num_layers: total layers
    - best_layer: layer with best (lowest) transfer score
    - layer_transfer_scores: transfer scores for all tested layers
    - accuracies: accuracy per language/phenomenon
    - transfer_scores: transfer scores using best layer
    - topology_results: full topology data for all layers
    """
    print(f"\n{'='*60}")
    print(f"Benchmarking: {model_name}")
    print(f"{'='*60}")
    
    # Load model
    model, tokenizer, device = load_model_and_tokenizer(model_name)
    
    # Determine number of layers and test EVERY layer
    num_layers = model.config.num_hidden_layers if hasattr(model.config, 'num_hidden_layers') else 6
    print(f"Model has {num_layers} layers")
    
    # Test ALL layers: every single layer from 1 to num_layers
    # Note: hidden_states[0] is embeddings, hidden_states[1..num_layers] are transformer layers
    adjusted_layers = list(range(1, num_layers + 1))
    
    print(f"Testing ALL {num_layers} layers: layers {adjusted_layers[0]} through {adjusted_layers[-1]}")
    print(f"  (Will automatically select best layer for transfer score)")
    
    # Extract representations
    print("\nExtracting representations...")
    representations = {}
    accuracies = {}
    
    for lang in LANGUAGES:
        print(f"\n  Language: {lang}")
        try:
            ds = load_dataset("jumelet/multiblimp", lang)["train"]
        except Exception as e:
            print(f"    Failed to load {lang}: {e}")
            continue
        
        representations[lang] = {}
        accuracies[lang] = {}
        
        for phenomenon in PHENOMENA:
            print(f"    Phenomenon: {phenomenon}")
            # Use fewer samples for faster benchmarking
            n_samples = min(100, N_SAMPLES_PER_CONDITION)
            good_sents, bad_sents = sample_pairs(ds, phenomenon, n_samples)
            
            if len(good_sents) < 10:
                print(f"      Skipping: too few samples ({len(good_sents)})")
                continue
            
            # Compute accuracy
            acc = compute_accuracy(model, tokenizer, device, ds, phenomenon, len(good_sents))
            accuracies[lang][phenomenon] = acc
            print(f"      Accuracy: {acc:.3f}")
            
            # Extract representations
            representations[lang][phenomenon] = {"good": {}, "bad": {}}
            
            for layer in adjusted_layers:
                X_good = extract_hidden_states(model, tokenizer, device, good_sents, layer, "mean")
                X_bad = extract_hidden_states(model, tokenizer, device, bad_sents, layer, "mean")
                
                representations[lang][phenomenon]["good"][layer] = X_good
                representations[lang][phenomenon]["bad"][layer] = X_bad
    
    # Compute topology
    print("\nComputing topology...")
    topology_results = {}
    
    for lang, phenomena in representations.items():
        topology_results[lang] = {}
        
        for phenomenon, conditions in phenomena.items():
            topology_results[lang][phenomenon] = {}
            
            for layer_idx in conditions["good"].keys():
                X_good = conditions["good"][layer_idx]
                X_bad = conditions["bad"][layer_idx]
                
                # PCA reduction
                X_all = np.vstack([X_good, X_bad])
                n_components = min(50, X_all.shape[0] - 1, X_all.shape[1])
                pca = PCA(n_components=n_components)
                X_all_pca = pca.fit_transform(X_all)
                X_good_pca = X_all_pca[:len(X_good)]
                X_bad_pca = X_all_pca[len(X_good):]
                
                # Compute persistence
                dgms_good = compute_persistence(X_good_pca, maxdim=1)
                dgms_bad = compute_persistence(X_bad_pca, maxdim=1)
                
                # Persistence images
                pimg_good_h1 = persistence_to_image(
                    dgms_good[1] if len(dgms_good) > 1 else np.array([]),
                    50, 0.1
                )
                pimg_bad_h1 = persistence_to_image(
                    dgms_bad[1] if len(dgms_bad) > 1 else np.array([]),
                    50, 0.1
                )
                
                topology_results[lang][phenomenon][layer_idx] = {
                    "pimg_good_h1": pimg_good_h1,
                    "pimg_bad_h1": pimg_bad_h1,
                }
    
    # STEP: Layer verification - compute transfer scores for ALL layers to find the best one
    print("\n" + "="*60)
    print("LAYER VERIFICATION: Computing transfer scores and checking layer qualifications...")
    print("="*60)
    layer_transfer_scores = {}
    layer_qualifications = {}
    
    for layer in adjusted_layers:
        print(f"  Layer {layer}:")
        # Check if layer qualifies (cross-lang same-phenom < within-lang diff-phenom)
        qualifies, cross_mean, within_mean, p_value = layer_qualifies(topology_results, layer_idx=layer)
        layer_qualifications[layer] = {
            'qualifies': qualifies,
            'cross_lang_mean': cross_mean,
            'within_lang_mean': within_mean,
            'p_value': p_value,
        }
        
        # Compute transfer scores
        scores, within_dists = compute_transfer_score(topology_results, layer_idx=layer)
        avg_score = np.mean([v for v in scores.values() if not np.isnan(v)])
        
        if not np.isnan(avg_score):
            layer_transfer_scores[layer] = {
                'avg': avg_score,
                'per_phenomenon': scores,
                'within_lang_dists': within_dists,
            }
            status = "✓ QUALIFIED" if qualifies else "✗ NOT QUALIFIED"
            print(f"    Transfer score: {avg_score:.4f} | Cross-lang: {cross_mean:.4f} | Within-lang: {within_mean:.4f} | {status}")
            if not np.isnan(p_value):
                print(f"    p-value: {p_value:.4f}")
        else:
            print(f"    Could not compute transfer score")
    
    # Find the best layer: among QUALIFIED layers, pick the one with lowest transfer score
    qualified_layers = {k: v for k, v in layer_transfer_scores.items() 
                       if layer_qualifications[k]['qualifies']}
    
    if qualified_layers:
        best_layer = min(qualified_layers.keys(), key=lambda k: qualified_layers[k]['avg'])
        best_transfer_scores = qualified_layers[best_layer]['per_phenomenon']
        print(f"\n  Layer-wise transfer scores (QUALIFIED layers only):")
        for layer in sorted(qualified_layers.keys()):
            avg = qualified_layers[layer]['avg']
            marker = " <-- BEST" if layer == best_layer else ""
            print(f"    Layer {layer}: {avg:.4f}{marker}")
        
        if len(qualified_layers) < len(layer_transfer_scores):
            print(f"\n  Note: {len(layer_transfer_scores) - len(qualified_layers)} layers did not qualify")
            print(f"        (cross-language same-phenomenon distances not significantly lower than within-language different-phenomenon)")
    else:
        # Fallback: if no layers qualify, use the one with lowest transfer score anyway
        print(f"\n  WARNING: No layers qualified! Using layer with lowest transfer score anyway.")
        if layer_transfer_scores:
            best_layer = min(layer_transfer_scores.keys(), key=lambda k: layer_transfer_scores[k]['avg'])
            best_transfer_scores = layer_transfer_scores[best_layer]['per_phenomenon']
            print(f"  Selected layer {best_layer} with transfer score {layer_transfer_scores[best_layer]['avg']:.4f}")
        else:
            # Final fallback: use middle layer
            middle_layer = num_layers // 2
            best_layer = middle_layer
            scores, _ = compute_transfer_score(topology_results, layer_idx=middle_layer)
            best_transfer_scores = scores
            print(f"  Fallback: Using middle layer {middle_layer}")
    
    return {
        "model": model_name,
        "num_layers": num_layers,
        "tested_layers": adjusted_layers,  # All layers we tested
        "best_layer": best_layer,  # The layer with best (lowest) transfer score among qualified layers
        "layer_transfer_scores": layer_transfer_scores,  # All layers for analysis
        "layer_qualifications": layer_qualifications,  # Qualification status for each layer
        "accuracies": accuracies,
        "transfer_scores": best_transfer_scores,  # Use best layer
        "topology_results": topology_results,  # Save for later analysis
    }


def main():
    """
    Benchmark multiple models on MultiBLiMP with topological transfer scores.
    
    Note: Some models (especially LLaMA) may require Hugging Face authentication.
    Set HF_TOKEN environment variable or use: huggingface-cli login
    Models that fail to load will be skipped gracefully.
    """
    # Models to benchmark (expanded list: diverse monolingual and multilingual)
    all_models = [
        # ========== Monolingual English models ==========
        "distilgpt2",           # Small (6 layers)
        "gpt2",                 # Medium (12 layers)
        "gpt2-medium",          # Large (24 layers)
        "gpt2-large",           # XL (36 layers)
        "EleutherAI/gpt-neo-125M", # GPT-Neo (12 layers, different architecture)
        
        # ========== Multilingual Bloom models ==========
        "bigscience/bloom-560m",  # Small (24 layers, 560M params)
        "bigscience/bloom-1b1",   # Medium (24 layers, 1.1B params)
        "bigscience/bloom-1b7",   # Large (24 layers, 1.7B params)
        "ai-forever/mGPT",        # Multilingual GPT (24 layers, 60+ languages)
        "facebook/xglm-1.7B",     # XGLM multilingual (24 layers, 1.7B)
        
        # ========== LLaMA models (various sizes) ==========
        # Note: Access has been granted for gated models
        "meta-llama/Llama-2-7b-hf",        # LLaMA 2 7B (32 layers) - access granted
        # "meta-llama/Llama-2-13b-hf",       # LLaMA 2 13B (40 layers) - TOO LARGE, removed
        "NousResearch/Llama-2-7b-hf",      # Community version
        
        # ========== Mistral models ==========
        "mistralai/Mistral-7B-v0.1",       # Mistral 7B (32 layers)
        "mistralai/Mistral-7B-Instruct-v0.1", # Mistral 7B Instruct
        
        # ========== Other popular models ==========
        "microsoft/phi-2",                  # Phi-2 (32 layers, 2.7B)
        "google/gemma-2b",                  # Gemma 2B (18 layers)
        "google/gemma-7b",                  # Gemma 7B (28 layers)
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0", # TinyLlama 1.1B (22 layers)
        "EleutherAI/pythia-1.4b",           # Pythia 1.4B (16 layers)
        "EleutherAI/pythia-2.8b",           # Pythia 2.8B (32 layers)
        "stabilityai/stablelm-base-alpha-3b", # StableLM 3B (16 layers)
        "tiiuae/falcon-7b",                 # Falcon 7B (32 layers)
        "tiiuae/falcon-7b-instruct",        # Falcon 7B Instruct
        
        # ========== Qwen models (Alibaba) ==========
        # Note: Qwen-1.8B doesn't exist, removed
        "Qwen/Qwen-7B",                     # Qwen 7B (32 layers)
        # "Qwen/Qwen-14B",                    # Qwen 14B (40 layers) - TOO LARGE, removed
        "Qwen/Qwen2-0.5B",                  # Qwen2 0.5B (small)
        "Qwen/Qwen2-1.5B",                  # Qwen2 1.5B
        "Qwen/Qwen2-7B",                    # Qwen2 7B
        "Qwen/Qwen2.5-0.5B",                # Qwen2.5 0.5B
        "Qwen/Qwen2.5-1.5B",                # Qwen2.5 1.5B
        "Qwen/Qwen2.5-7B",                  # Qwen2.5 7B
        
        # ========== GLM models (Tsinghua) ==========
        "THUDM/glm-10b-chinese",            # GLM-10B Chinese (28 layers)
        "THUDM/chatglm-6b",                 # ChatGLM-6B (28 layers)
        "THUDM/chatglm2-6b",                # ChatGLM2-6B (28 layers)
        "THUDM/chatglm3-6b",                # ChatGLM3-6B (28 layers)
        "THUDM/glm-4-9b-chat",               # GLM-4-9B Chat (if available)
        
        # ========== Additional multilingual models ==========
        "facebook/mbart-large-50",          # mBART multilingual (24 layers)
        "google/mt5-small",                 # mT5 small (8 layers, multilingual)
        "google/mt5-base",                   # mT5 base (12 layers, multilingual)
        
        # ========== Other Chinese/Asian models ==========
        "baichuan-inc/Baichuan2-7B-Base",   # Baichuan2 7B (Chinese)
        "01-ai/Yi-6B",                      # Yi 6B (Chinese)
        # "01-ai/Yi-34B",                     # Yi 34B (Chinese, large) - TOO LARGE, removed
        "internlm/internlm-7b",             # InternLM 7B (Chinese)
        # "internlm/internlm-20b",            # InternLM 20B (Chinese, large) - TOO LARGE, removed
        
        # ========== Jan AI models ==========
        "janhq/jan-v1",                      # Jan-v1 (~4B, reasoning & web search)
        "janhq/jan-nano",                    # Jan-Nano (~4B, long context 32k/128k)
        "janhq/lucy",                        # Lucy (~1.7B, mobile-optimized)
        # "janhq/jan-v2-vl-max",              # Jan-v2-VL-Max (30B, multimodal) - TOO LARGE, removed
        # Alternative naming patterns (will try if above fail)
        "jan-ai/jan-v1",
        "jan-ai/jan-nano",
        "jan-ai/lucy",
        
        # ========== Additional models ==========
        "mosaicml/mpt-7b",                  # MPT-7B (32 layers)
        # "mosaicml/mpt-30b",                  # MPT-30B (48 layers, large) - TOO LARGE, removed
        "togethercomputer/RedPajama-INCITE-7B-Base", # RedPajama 7B
        "bigcode/starcoder",                 # StarCoder (40 layers, code-focused)
        "bigcode/starcoder2-3b",              # StarCoder2 3B
        "bigcode/starcoder2-7b",              # StarCoder2 7B
    ]
    
    # Check which models are already completed
    output_path = os.path.join(RESULTS_DIR, "model_benchmark.csv")
    completed_models = set()
    if os.path.exists(output_path):
        try:
            existing_df = pd.read_csv(output_path)
            completed_models = set(existing_df["Model"].values)
            print(f"Found {len(completed_models)} already completed models: {sorted(completed_models)}")
        except Exception as e:
            print(f"Could not read existing results: {e}")
    
    # Filter to only missing models
    models = [m for m in all_models if m not in completed_models]
    
    if not models:
        print("All models already benchmarked!")
        return
    
    print(f"\nRunning benchmark for {len(models)} missing models: {models}")
    
    results = []
    
    for model_name in models:
        try:
            result = benchmark_model(model_name)
            results.append(result)
        except Exception as e:
            print(f"\nError benchmarking {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Create comparison table
    print("\n" + "="*60)
    print("BENCHMARK RESULTS")
    print("="*60)
    
    rows = []
    for result in results:
        model_name = result["model"]
        accuracies = result["accuracies"]
        transfer_scores = result["transfer_scores"]
        
        # Average accuracy across languages and phenomena
        all_accs = []
        for lang, phenom_dict in accuracies.items():
            for phenom, acc in phenom_dict.items():
                if not np.isnan(acc):
                    all_accs.append(acc)
        
        avg_acc = np.mean(all_accs) if all_accs else np.nan
        
        # Average transfer score
        all_transfers = [v for v in transfer_scores.values() if not np.isnan(v)]
        avg_transfer = np.mean(all_transfers) if all_transfers else np.nan
        
        best_layer = result.get("best_layer", "N/A")
        tested_layers = result.get("tested_layers", [])
        num_layers = result.get("num_layers", "N/A")
        layer_scores = result.get("layer_transfer_scores", {})
        
        rows.append({
            "Model": model_name,
            "Layers": str(num_layers),
            "Tested Layers": str(len(tested_layers)) if tested_layers else "N/A",
            "Best Layer": str(best_layer),
            "Avg Accuracy": f"{avg_acc:.3f}" if not np.isnan(avg_acc) else "N/A",
            "Avg Transfer Score": f"{avg_transfer:.4f}" if not np.isnan(avg_transfer) else "N/A",
        })
        
        print(f"\n{model_name}:")
        print(f"  Total Layers: {num_layers}, Tested: {len(tested_layers)} layers, Best Layer: {best_layer}")
        layer_qualifications = result.get("layer_qualifications", {})
        if layer_scores:
            print(f"  Layer-wise transfer scores (qualified layers only):")
            for layer in sorted(layer_scores.keys()):
                avg = layer_scores[layer]['avg']
                qual_info = layer_qualifications.get(layer, {})
                qualifies = qual_info.get('qualifies', False)
                marker = " <-- BEST" if layer == best_layer else ""
                qual_marker = " [QUALIFIED]" if qualifies else " [NOT QUALIFIED]"
                print(f"    Layer {layer}: {avg:.4f}{qual_marker}{marker}")
        print(f"  Average Accuracy: {avg_acc:.3f}" if not np.isnan(avg_acc) else "  Average Accuracy: N/A")
        print(f"  Average Transfer Score (best qualified layer): {avg_transfer:.4f}" if not np.isnan(avg_transfer) else "  Average Transfer Score: N/A")
    
    # Save results (append to existing if present)
    df_new = pd.DataFrame(rows)
    output_path = os.path.join(RESULTS_DIR, "model_benchmark.csv")
    
    if os.path.exists(output_path) and len(completed_models) > 0:
        # Append to existing
        df_existing = pd.read_csv(output_path)
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        df_combined.to_csv(output_path, index=False)
        print(f"\nAppended {len(df_new)} new results to existing benchmark results: {output_path}")
    else:
        # Create new file
        df_new.to_csv(output_path, index=False)
        print(f"\nSaved benchmark results to: {output_path}")
    
    # Save detailed results (append to existing pickle)
    pickle_path = os.path.join(RESULTS_DIR, "model_benchmark_detailed.pkl")
    if os.path.exists(pickle_path):
        try:
            with open(pickle_path, "rb") as f:
                existing_results = pickle.load(f)
            all_results = existing_results + results
        except Exception as e:
            print(f"Could not load existing pickle, creating new: {e}")
            all_results = results
    else:
        all_results = results
    
    with open(pickle_path, "wb") as f:
        pickle.dump(all_results, f)
    print(f"Saved detailed results to: {pickle_path}")


if __name__ == "__main__":
    main()
