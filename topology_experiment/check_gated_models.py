"""
Check which models in the benchmark list are gated (require access approval).
"""

import os
from transformers import AutoTokenizer

HF_TOKEN = os.getenv("HF_TOKEN")

# All models from benchmark list
all_models = [
    # Monolingual
    "distilgpt2", "gpt2", "gpt2-medium", "gpt2-large", "EleutherAI/gpt-neo-125M",
    # Multilingual Bloom
    "bigscience/bloom-560m", "bigscience/bloom-1b1", "bigscience/bloom-1b7",
    "ai-forever/mGPT", "facebook/xglm-1.7B",
    # LLaMA
    "meta-llama/Llama-2-7b-hf", "meta-llama/Llama-2-13b-hf", "NousResearch/Llama-2-7b-hf",
    # Mistral
    "mistralai/Mistral-7B-v0.1", "mistralai/Mistral-7B-Instruct-v0.1",
    # Other
    "microsoft/phi-2", "google/gemma-2b", "google/gemma-7b",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "EleutherAI/pythia-1.4b", "EleutherAI/pythia-2.8b",
    "stabilityai/stablelm-base-alpha-3b", "tiiuae/falcon-7b", "tiiuae/falcon-7b-instruct",
    # Qwen
    "Qwen/Qwen-1.8B", "Qwen/Qwen-7B", "Qwen/Qwen-14B",
    "Qwen/Qwen2-0.5B", "Qwen/Qwen2-1.5B", "Qwen/Qwen2-7B",
    "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B",
    # GLM
    "THUDM/glm-10b-chinese", "THUDM/chatglm-6b", "THUDM/chatglm2-6b",
    "THUDM/chatglm3-6b", "THUDM/glm-4-9b-chat",
    # Multilingual
    "facebook/mbart-large-50", "google/mt5-small", "google/mt5-base",
    # Chinese
    "baichuan-inc/Baichuan2-7B-Base", "01-ai/Yi-6B", "01-ai/Yi-34B",
    "internlm/internlm-7b", "internlm/internlm-20b",
    # Jan AI
    "janhq/jan-v1", "janhq/jan-nano", "janhq/lucy", "janhq/jan-v2-vl-max",
    # Additional
    "mosaicml/mpt-7b", "mosaicml/mpt-30b",
    "togethercomputer/RedPajama-INCITE-7B-Base",
    "bigcode/starcoder", "bigcode/starcoder2-3b", "bigcode/starcoder2-7b",
]

print("Checking which models are gated (require access approval)...")
print("=" * 70)
print(f"Using HF Token: {HF_TOKEN[:10]}...")
print("=" * 70)

gated_models = []
accessible_models = []
error_models = []

for model_name in all_models:
    try:
        print(f"\nChecking: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            token=HF_TOKEN,
            trust_remote_code=True
        )
        accessible_models.append(model_name)
        print(f"  ✅ Accessible")
    except Exception as e:
        error_msg = str(e)
        if "gated" in error_msg.lower() or "restricted" in error_msg.lower() or "authorized" in error_msg.lower():
            gated_models.append(model_name)
            print(f"  🔒 GATED - Requires access approval")
            print(f"     Link: https://huggingface.co/{model_name}")
        elif "401" in error_msg or "403" in error_msg:
            gated_models.append(model_name)
            print(f"  🔒 GATED - HTTP {error_msg.split('Client Error')[0]}")
            print(f"     Link: https://huggingface.co/{model_name}")
        else:
            error_models.append((model_name, error_msg))
            print(f"  ❌ Error: {error_msg[:100]}")

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"\n✅ Accessible models: {len(accessible_models)}")
print(f"🔒 Gated models (need access): {len(gated_models)}")
print(f"❌ Error models: {len(error_models)}")

if gated_models:
    print("\n" + "=" * 70)
    print("GATED MODELS - Request Access at:")
    print("=" * 70)
    for model in gated_models:
        print(f"\n{model}")
        print(f"  https://huggingface.co/{model}")

if error_models:
    print("\n" + "=" * 70)
    print("MODELS WITH ERRORS:")
    print("=" * 70)
    for model, error in error_models[:5]:  # Show first 5
        print(f"\n{model}")
        print(f"  {error[:150]}")

print("\n" + "=" * 70)
print("Next steps:")
print("1. Visit the links above for gated models")
print("2. Click 'Agree and access repository' or 'Request access'")
print("3. Wait for approval (some are automatic)")
print("4. Re-run the benchmark")
print("=" * 70)
