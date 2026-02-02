# Cross-linguistic Topological Invariance Experiment

## Goal
Test whether LMs use **similar mechanisms across languages** by comparing the **topological signatures** of hidden-state manifolds for grammatical vs ungrammatical sentences.

## Hypothesis
If mechanisms are language-invariant, persistence signatures for the **same phenomenon** should be **more similar across languages** than signatures for **different phenomena** within the same language.

---

## Experimental Table

| Parameter | Value | Notes |
|-----------|-------|-------|
| **Languages** | eng, tur, fin, rus, sme | Typologically diverse |
| **Phenomena** | SV-# (number), SV-P (person), SV-G (gender) | Subject-verb agreement |
| **Model** | distilgpt2 | Baseline; scale up later |
| **Layers** | -1, 6, 3 | Last, mid, early |
| **Pooling** | mean | Mean of token embeddings |
| **N samples** | 200 per (lang, phenomenon) | |
| **PCA dim** | 50 | Before topology |
| **Homology** | H0, H1 | Focus on H1 (loops) |
| **Metric** | Persistence image L2 | Also Wasserstein |

---

## Pipeline

### Step 1: Extract representations (`extract_representations.py`)
- Load MultiBLiMP for each language
- Filter by phenomenon
- Extract hidden states (mean pooling over tokens)
- Save to `results/representations.pkl`

### Step 2: Compute topology (`compute_topology.py`)
- PCA reduction to 50 dims
- Vietoris-Rips persistence (H0, H1)
- Convert to persistence images
- Compute Wasserstein distances
- Save to `results/topology.pkl`

### Step 3: Analyze invariance (`analyze_invariance.py`)
- Compute **same-phenomenon cross-language** distances
- Compute **cross-phenomenon same-language** distances
- Statistical test (Mann-Whitney U)
- Report per-layer results
- Save to `results/invariance_summary.csv`

---

## Run

```bash
chmod +x run_experiment.sh
./run_experiment.sh
```

Or step by step:
```bash
python extract_representations.py
python compute_topology.py
python analyze_invariance.py
```

---

## Expected Outputs

1. `results/representations.pkl` — hidden-state embeddings
2. `results/topology.pkl` — persistence diagrams and images
3. `results/invariance_summary.csv` — statistical summary table

---

## Interpretation

- **p < 0.05** with **positive effect**: same-phenomenon cross-language distances are smaller → **mechanism invariance supported**
- **p > 0.05**: no evidence for invariance; mechanisms may be language-specific
- **Layer differences**: if mid-layer shows stronger invariance, structural mechanisms emerge early

---

## Extensions

1. **More phenomena**: case, word order, long-distance dependencies
2. **Larger models**: GPT-2 medium/large, multilingual LMs
3. **Token-level topology**: instead of sentence-level pooling
4. **Causal interventions**: perturb cues and track topology changes
