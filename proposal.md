# Topological Signatures for Cross-Linguistic Evaluation of Language Models

## Motivation

Current language model evaluations focus primarily on high-resource languages, leaving low-resource languages—which often exhibit structurally different morphosyntactic phenomena—underrepresented. Standard accuracy metrics (e.g., minimal pair comparisons) tell us *whether* a model succeeds but not *how* it represents grammatical knowledge internally. This gap limits our ability to (1) compare models meaningfully across typologically diverse languages, and (2) understand whether multilingual models use shared or language-specific mechanisms.

## Research Question

**Do language models develop invariant internal representations for the same grammatical phenomenon across languages, and can topological signatures quantify this?**

## Approach

We propose using **topological data analysis (TDA)** on LM hidden-state manifolds to create language-agnostic evaluation metrics:

1. **Representation Extraction**: For minimal pairs (grammatical/ungrammatical) from MultiBLiMP across 5+ typologically diverse languages, extract hidden states from multiple layers.

2. **Topological Signatures**: Compute persistence diagrams (H₁ homology) capturing the "shape" of representation manifolds—loops, connectivity, and geometric structure that are invariant to rotation/scaling.

3. **Cross-Linguistic Invariance Test**: Measure whether topological distances are smaller *across languages for the same phenomenon* than *across phenomena within a language*. Significant invariance suggests shared mechanisms.

4. **Layer-wise Analysis**: Track where invariance emerges (early/mid/late layers) to localize grammatical processing.

## Preliminary Results

Using Bloom-560m on 5 languages (English, Turkish, Finnish, Russian, Northern Sami) and 2 phenomena (number/person agreement):

| Layer | Same-phenom cross-lang | Cross-phenom same-lang | p-value |
|-------|------------------------|------------------------|---------|
| 12 (mid) | 0.0054 | 0.0085 | **0.058** |

Layer 12 shows a near-significant trend toward invariance—topological signatures for the *same phenomenon* are more similar across languages than signatures for *different phenomena* within a language. This suggests multilingual models may encode grammatical structure in language-agnostic geometric forms.

## Expected Contributions

1. **Novel evaluation metric**: Topological distance as a complement to accuracy, capturing *representational similarity* rather than just behavioral correctness.

2. **Low-resource language coverage**: Metrics that transfer without language-specific tuning, enabling evaluation on under-resourced languages like Northern Sami.

3. **Mechanistic insight**: Identifying *where* (which layers) and *whether* (invariant vs. language-specific) grammatical knowledge is encoded.

4. **Model comparison**: A principled way to compare models' cross-linguistic generalization beyond aggregate accuracy.

## Timeline

- **Months 1–3**: Scale experiments (more languages, phenomena, larger models)
- **Months 4–6**: Develop robust invariance metrics and statistical tests
- **Months 7–9**: Apply to model comparison (monolingual vs. multilingual)
- **Months 10–12**: Release benchmark and write-up

## References

- Arnett et al. (2024). MultiBLiMP: Multilingual Benchmark of Linguistic Minimal Pairs.
- Carlsson (2009). Topology and Data. *Bulletin of the AMS*.
