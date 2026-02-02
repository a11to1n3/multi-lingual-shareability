# Topological Signatures for Cross-Linguistic Evaluation of Language Models

This repository explores using **Topological Data Analysis (TDA)** to evaluate how language models represent grammatical knowledge across typologically diverse languages.

## Project Structure

- `topology_experiment/`: Main experimental code for extracting representations, computing persistence diagrams, and analyzing cross-linguistic invariance.
- `multiblimp/`: A modified implementation of the [MultiBLiMP](https://arxiv.org/abs/2504.02768) benchmark, used for generating linguistic minimal pairs across multiple languages.
- `evaluate_multiblimp.py`: Top-level script for model evaluation on MultiBLiMP.
- `proposal.md`: Summary of the research motivation, questions, and preliminary results.

## Key Features

- **Cross-Linguistic Invariance**: Testing whether LMs develop shared internal representations for grammatical phenomena (number/person agreement) across languages.
- **Topological Signatures**: Using persistence diagrams (H1 homology) to capture the geometry of hidden-state manifolds.
- **Support for Low-Resource Languages**: Evaluation metrics that transfer without language-specific tuning.

## Getting Started

1. **Environment Setup**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r topology_experiment/requirements.txt
   pip install -r multiblimp/requirements.txt
   ```

2. **Run Experiments**:
   Refer to `topology_experiment/README.md` for details on running the topological analysis pipeline.

3. **MultiBLiMP Evaluation**:
   Refer to `multiblimp/README.md` for datasets and evaluation scripts.

## Citation

If you use this work, please cite:
- MultiBLiMP (Jumelet et al., 2025)
- Arnett et al. (2024)
