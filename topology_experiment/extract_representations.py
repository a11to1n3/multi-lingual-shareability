"""
Step 1: Extract hidden-state representations from LM for MultiBLiMP pairs.
"""

import os
import pickle
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# Get HF token from environment
HF_TOKEN = os.getenv("HF_TOKEN")

from config import (
    LANGUAGES, PHENOMENA, MODEL_NAME, LAYERS, POOLING,
    N_SAMPLES_PER_CONDITION, RANDOM_SEED, RESULTS_DIR,
)

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


def load_model_and_tokenizer(model_name: str):
    """Load model with error handling for various issues."""
    # Load tokenizer with token if available
    tokenizer_kwargs = {"trust_remote_code": True}
    if HF_TOKEN:
        tokenizer_kwargs["token"] = HF_TOKEN
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
    except Exception as e:
        print(f"  Warning: Tokenizer loading issue: {e}, trying without trust_remote_code")
        try:
            tokenizer_kwargs.pop("trust_remote_code", None)
            tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
        except Exception as e2:
            print(f"  Error: Could not load tokenizer: {e2}")
            raise
    
    # Set pad token if missing
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Determine if model is very large (13B+ needs device_map, 7B should fit on single GPU)
    is_very_large = any(x in model_name.lower() for x in ['13b', '20b', '30b', '34b', '40b', '70b', '90b'])
    is_large_model = any(x in model_name.lower() for x in ['7b', 'llama', 'mistral', 'falcon'])
    
    # Try loading with different strategies
    load_kwargs = {
        "output_hidden_states": True,
        "trust_remote_code": True,
    }
    if HF_TOKEN:
        load_kwargs["token"] = HF_TOKEN
    
    # For very large models (13B+), use device_map with max_memory to keep on GPU
    # For 7B models, try single GPU first with float16
    if is_very_large and torch.cuda.is_available():
        load_kwargs["device_map"] = "auto"
        load_kwargs["torch_dtype"] = torch.float16
        # Use most of GPU memory (13B needs ~26GB in float16, so allow CPU offloading if needed)
        # But prefer GPU: use 22GB to leave room, allow CPU for overflow
        load_kwargs["max_memory"] = {0: "22GB", "cpu": "30GB"}
    elif is_large_model and torch.cuda.is_available():
        # Try float16 but keep on single GPU
        load_kwargs["torch_dtype"] = torch.float16
    
    try:
        # First try with safetensors
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            use_safetensors=True,
            **load_kwargs
        )
    except Exception as e1:
        try:
            # Fallback: try without safetensors
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                **load_kwargs
            )
        except Exception as e2:
            try:
                # Last resort: try with float16 and no device_map
                fallback_kwargs = {k: v for k, v in load_kwargs.items() if k not in ["device_map", "torch_dtype"]}
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16,
                    **fallback_kwargs
                )
                if not is_large_model:
                    model.to(device)
            except Exception as e3:
                print(f"  Error: All loading strategies failed. Last error: {e3}")
                raise
    
    # If model wasn't moved via device_map, move it manually to ensure single device
    if "device_map" not in load_kwargs:
        if hasattr(model, 'to'):
            print(f"  Moving model to {device}...")
            model.to(device)
            print(f"  Model moved to {device}")
    else:
        # If using device_map, get device from model's device_map attribute (faster than iterating parameters)
        print(f"  Model loaded with device_map='auto' (already placed on devices)")
        try:
            # For device_map models, check the hf_device_map attribute
            if hasattr(model, 'hf_device_map'):
                # Get the device of the first layer (usually the most common device)
                device_map = model.hf_device_map
                if device_map:
                    # Find the first GPU device in the map
                    for key, dev in device_map.items():
                        if isinstance(dev, (int, str)) and ('cuda' in str(dev) or isinstance(dev, int)):
                            if isinstance(dev, int):
                                device = torch.device(f"cuda:{dev}")
                            else:
                                device = torch.device(dev)
                            break
                    print(f"  Model distributed, primary device: {device}")
                else:
                    print(f"  Using default device: {device}")
            else:
                # For models loaded with device_map, inputs will be automatically moved
                # Use cuda:0 as default for input placement
                device = torch.device("cuda:0")
                print(f"  Using device: {device} for inputs (model uses device_map)")
        except Exception as e:
            print(f"  Warning: Could not determine device: {e}")
            device = torch.device("cuda:0")
            print(f"  Using default device: {device}")
    
    print(f"  Setting model to eval mode...")
    model.eval()
    print(f"  Model ready on device: {device}")
    return model, tokenizer, device


def extract_hidden_states(
    model,
    tokenizer,
    device,
    sentences: list,
    layer_idx: int,
    pooling: str,
) -> np.ndarray:
    embeddings = []
    # For device_map models, inputs will be automatically moved, so use cuda:0
    input_device = device if isinstance(device, torch.device) else torch.device(str(device))
    if hasattr(model, 'hf_device_map'):
        # Model uses device_map, inputs should go to the primary GPU device
        input_device = torch.device("cuda:0")
    
    for sent in tqdm(sentences, desc=f"Layer {layer_idx}", leave=False):
        inputs = tokenizer(sent, return_tensors="pt", truncation=True, max_length=128)
        inputs = {k: v.to(input_device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        hidden = outputs.hidden_states[layer_idx][0]  # (seq_len, hidden_dim)
        
        # Pooling
        if pooling == "mean":
            emb = hidden.mean(dim=0)
        elif pooling == "last":
            emb = hidden[-1]
        elif pooling == "first":
            emb = hidden[0]
        else:
            raise ValueError(f"Unknown pooling: {pooling}")
        
        embeddings.append(emb.cpu().numpy())
    return np.stack(embeddings)


def sample_pairs(dataset, phenomenon: str, n: int):
    """Sample n pairs for a given phenomenon."""
    filtered = [row for row in dataset if row.get("phenomenon") == phenomenon]
    if len(filtered) < n:
        print(f"Warning: only {len(filtered)} samples for {phenomenon}")
        n = len(filtered)
    indices = np.random.choice(len(filtered), size=n, replace=False)
    sampled = [filtered[i] for i in indices]
    good = [row["sen"] for row in sampled]
    bad = [row["wrong_sen"] for row in sampled]
    return good, bad


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    model, tokenizer, device = load_model_and_tokenizer(MODEL_NAME)
    
    results = {}
    
    for lang in LANGUAGES:
        print(f"\n=== Language: {lang} ===")
        try:
            ds = load_dataset("jumelet/multiblimp", lang)["train"]
        except Exception as e:
            print(f"Failed to load {lang}: {e}")
            continue
        
        results[lang] = {}
        
        for phenomenon in PHENOMENA:
            print(f"  Phenomenon: {phenomenon}")
            good_sents, bad_sents = sample_pairs(ds, phenomenon, N_SAMPLES_PER_CONDITION)
            
            if len(good_sents) < 10:
                print(f"    Skipping: too few samples ({len(good_sents)})")
                continue
            
            results[lang][phenomenon] = {"good": {}, "bad": {}}
            
            for layer_idx in LAYERS:
                print(f"    Layer {layer_idx}...")
                X_good = extract_hidden_states(model, tokenizer, device, good_sents, layer_idx, POOLING)
                X_bad = extract_hidden_states(model, tokenizer, device, bad_sents, layer_idx, POOLING)
                
                results[lang][phenomenon]["good"][layer_idx] = X_good
                results[lang][phenomenon]["bad"][layer_idx] = X_bad
    
    # Save
    out_path = os.path.join(RESULTS_DIR, "representations.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(results, f)
    print(f"\nSaved representations to {out_path}")


if __name__ == "__main__":
    main()
