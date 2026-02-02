# Gated Models - Access Request Links

This document lists all gated models in the benchmark and provides direct links to request access.

## How to Request Access

1. Click on each link below
2. Log in to your Hugging Face account (make sure you're logged in with the account that has the token: `YOUR_HF_TOKEN`)
3. Click "Agree and access repository" or "Request access"
4. Wait for approval (some are automatic, others require manual approval)

---

## Confirmed Gated Models (from log errors)

### Meta LLaMA Models
- ✅ **meta-llama/Llama-2-7b-hf**
  - Link: https://huggingface.co/meta-llama/Llama-2-7b-hf
  - Status: Requires access approval
  - Action: Click "Agree and access repository"

- ✅ **meta-llama/Llama-2-13b-hf**
  - Link: https://huggingface.co/meta-llama/Llama-2-13b-hf
  - Status: Requires access approval
  - Action: Click "Agree and access repository"

---

## Potentially Gated Models (commonly gated, check these)

### Mistral Models
- **mistralai/Mistral-7B-v0.1**
  - Link: https://huggingface.co/mistralai/Mistral-7B-v0.1
  - Check if gated

- **mistralai/Mistral-7B-Instruct-v0.1**
  - Link: https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.1
  - Check if gated

### Qwen Models (Alibaba)
- **Qwen/Qwen-7B**
  - Link: https://huggingface.co/Qwen/Qwen-7B
  - Check if gated

- **Qwen/Qwen-14B**
  - Link: https://huggingface.co/Qwen/Qwen-14B
  - Check if gated

- **Qwen/Qwen2-7B**
  - Link: https://huggingface.co/Qwen/Qwen2-7B
  - Check if gated

- **Qwen/Qwen2.5-7B**
  - Link: https://huggingface.co/Qwen/Qwen2.5-7B
  - Check if gated

### GLM Models (Tsinghua)
- **THUDM/chatglm-6b**
  - Link: https://huggingface.co/THUDM/chatglm-6b
  - Check if gated

- **THUDM/chatglm2-6b**
  - Link: https://huggingface.co/THUDM/chatglm2-6b
  - Check if gated

- **THUDM/chatglm3-6b**
  - Link: https://huggingface.co/THUDM/chatglm3-6b
  - Check if gated

- **THUDM/glm-10b-chinese**
  - Link: https://huggingface.co/THUDM/glm-10b-chinese
  - Check if gated

### Chinese Models
- **baichuan-inc/Baichuan2-7B-Base**
  - Link: https://huggingface.co/baichuan-inc/Baichuan2-7B-Base
  - Check if gated

- **01-ai/Yi-6B**
  - Link: https://huggingface.co/01-ai/Yi-6B
  - Check if gated

- **01-ai/Yi-34B**
  - Link: https://huggingface.co/01-ai/Yi-34B
  - Check if gated

- **internlm/internlm-7b**
  - Link: https://huggingface.co/internlm/internlm-7b
  - Check if gated

- **internlm/internlm-20b**
  - Link: https://huggingface.co/internlm/internlm-20b
  - Check if gated

### Google Models
- **google/gemma-7b**
  - Link: https://huggingface.co/google/gemma-7b
  - Check if gated (Gemma models often require acceptance of terms)

- **google/gemma-2b**
  - Link: https://huggingface.co/google/gemma-2b
  - Check if gated

### Jan AI Models
- **janhq/jan-v2-vl-max**
  - Link: https://huggingface.co/janhq/jan-v2-vl-max
  - Check if gated

### Other Large Models
- **mosaicml/mpt-30b**
  - Link: https://huggingface.co/mosaicml/mpt-30b
  - Check if gated

---

## Quick Access Script

After requesting access, you can test if access is granted by running:

```bash
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('meta-llama/Llama-2-7b-hf', token='YOUR_HF_TOKEN')"
```

---

## Notes

1. **Automatic Approval**: Some models grant access immediately after you accept the license terms**
2. **Manual Approval**: Others (like Meta LLaMA) may take time for approval
3. **Token Required**: Even after approval, you need to use your HF token in the code
4. **Check Status**: Visit each model page to see if you have access

---

## Priority Models to Request Access For

Based on importance for the benchmark:

1. **meta-llama/Llama-2-7b-hf** (currently failing)
2. **meta-llama/Llama-2-13b-hf** (currently failing)
3. **mistralai/Mistral-7B-v0.1** (popular model)
4. **Qwen/Qwen-7B** (important multilingual model)
5. **google/gemma-7b** (if gated)

---

## After Requesting Access

Once you've requested access for the models above:
1. Wait for approval (check email or HF notifications)
2. The benchmark will automatically retry these models
3. Or restart the benchmark: `python benchmark_models.py`
