# Cloned Code Repositories

This directory contains six open-source reference repositories covering non-LLM SAE training & analysis, activation verbalizers / oracles, steering-based feature explanation, and automated interpretability evaluation.

---

## 1. InterPLM (`code/interPLM/`)
- **URL**: https://github.com/ElanaPearl/interPLM
- **Paper**: *InterPLM: Discovering Interpretable Features in Protein Language Models via Sparse Autoencoders* (Simon & Zou, Nature Methods 2025 / arXiv:2412.12101)
- **Purpose**: Complete pipeline for loading pretrained ESM-2 SAEs (`datasets/interplm_esm2_8m_sae/`), extracting protein embeddings, training TopK / BatchTopK / JumpReLU / ReLU SAEs, computing Swiss-Prot biological concept F1 scores, and running LLM auto-interpretation on protein SAE features.
- **Location**: `code/interPLM/`
- **Key files**:
  - `interplm/embedders/esm.py` — ESM-2 activation extraction hooks
  - `interplm/train/trainers/{top_k,batch_top_k,jump_relu,relu}.py` — SAE trainers
  - `interplm/analysis/activation_sampling.py` — sampling top-activating proteins/residues
  - `interplm/analysis/concepts/{compare_activations,calculate_f1,report_metrics}.py` — domain-level F1 concept evaluation
- **Notes**: Directly compatible with the downloaded `Elana/InterPLM-esm2-8m` checkpoints (`datasets/interplm_esm2_8m_sae/layer_*/ae_normalized.pt`).

---

## 2. Activation Oracles (`code/activation_oracles/`)
- **URL**: https://github.com/adamkarvonen/activation_oracles
- **Paper**: *Activation Oracles: Training and Evaluating LLMs as General-Purpose Activation Explainers* (Karvonen et al., 2025/2026, arXiv:2512.15674)
- **Purpose**: Reference implementation of norm-matched additive activation injection ($h'_i = h_i + \|h_i\| \cdot v_i / \|v_i\|$) at placeholder tokens (`?`) and LoRA fine-tuning of an LLM verbalizer backbone, plus Patchscopes zero-shot baselines and evaluation scripts.
- **Location**: `code/activation_oracles/`
- **Key files**:
  - `nl_probes/` — core activation injection hooks, verbalizer training, and inference utilities
  - `experiments/activation_oracle_demo.ipynb` — self-contained activation injection demo
  - `experiments/patchscopes/` — training-free Patchscopes baselines
  - `experiments/linear_probe.py` — linear probing baseline
- **Notes**: Directly adaptable to our **Direction 1 (Cross-Modal Projector + Activation Verbalizer)** by inserting a trainable MLP/affine projector $P_\phi: \mathbb{R}^{d_{\text{non-LLM}}} \to \mathbb{R}^{d_{\text{LLM}}}$ before norm-matched injection into a frozen/LoRA LLM backbone (e.g., Qwen2.5/Qwen3 or Llama-3).

---

## 3. LatentQA (`code/latentqa/`)
- **URL**: https://github.com/aypan17/latentqa
- **Paper**: *LatentQA: Teaching LLMs to Decode Activations into Natural Language* (Pan et al., ICLR 2026, arXiv:2412.08686)
- **Purpose**: Official Latent Interpretation Tuning (LIT) codebase for reading activations into natural-language QA and backpropagating natural-language control losses to steer activations.
- **Location**: `code/latentqa/`
- **Key files**:
  - `lit/train.py` — decoder LLM fine-tuning loop
  - `lit/reading.py` — open-ended activation reading/verbalization
  - `lit/control.py` — gradient-based steering through the verbalizer
  - `lit/utils/activation_utils.py` — activation patching & masking helpers
- **Notes**: Useful reference for activation-masking hygiene and gradient-based steering verification.

---

## 4. Delphi (`code/delphi/`)
- **URL**: https://github.com/EleutherAI/delphi
- **Paper**: *Automatically Interpreting Millions of Features in Large Language Models* (Paulo et al., ICML 2025, arXiv:2410.13928)
- **Purpose**: Standard open-source SAE auto-interpretability framework supporting LLM explanation generation and multiple scoring protocols (detection, fuzzing, simulation, surprisal, embedding, intervention).
- **Location**: `code/delphi/`
- **Key files**:
  - `delphi/explainers/` — prompt templates and explainer wrappers
  - `delphi/scorers/` — detection, fuzzing, simulation, and embedding scorers
  - `tests/test_scorers/` — unit tests illustrating scorer interfaces
- **Notes**: When adapting Delphi's detection/simulation scorers to non-LLM domains, apply the **shortcut-prevention fixes** from Chen (2026, `2610.37676`): random-offset natural windows, shuffled-explanation controls, explanation-free baselines, and McCann's (2026, `2605.12874`) discrimination / collision-adjusted scoring.

---

## 5. Dictionary Learning (`code/dictionary_learning/`)
- **URL**: https://github.com/saprmarks/dictionary_learning
- **Purpose**: Clean, battle-tested PyTorch library for training TopK, BatchTopK, Gated, JumpReLU, Matryoshka, and Standard SAEs on arbitrary activation buffers.
- **Location**: `code/dictionary_learning/`
- **Key files**:
  - `dictionary_learning/trainers/` — TopK, BatchTopK, Gated, JumpReLU, Standard SAE trainers
  - `dictionary_learning/training.py` — training loop with dead-feature resampling
  - `dictionary_learning/evaluation.py` — reconstruction MSE, $L_0$ sparsity, variance explained ($R^2$)
  - `dictionary_learning/pytorch_buffer.py` — activation buffer abstraction
- **Notes**: Ideal for fitting TopK / BatchTopK SAEs on `amazon/chronos-t5-small` / `chronos-t5-base` residual stream activations (matching *Dissecting Chronos*, 2603.10071).

---

## 6. Vision-Interp (`code/vision-interp/`)
- **URL**: https://github.com/HPAI-BSC/vision-interp
- **Paper**: *Language Models Can Explain Visual Features via Steering* (Ferrando et al., CVPR 2026, arXiv:2603.22593)
- **Purpose**: Implements Steering-based and hybrid Steering-informed Top-k SAE feature explanation for a non-LLM encoder, plus causal/input-based evaluation metrics.
- **Location**: `code/vision-interp/`
- **Key files**:
  - `src/steering_utils.py` — causal SAE feature steering hooks
  - `src/get_steering_explanations.py` — steering-based and hybrid verbalizer generation
  - `src/get_max_activating_vision.py` — top-k activating example collection
  - `src/evaluate_sae.py` — explanation evaluation suite
- **Notes**: Directly inspires our **Direction 3 (Causal / Steering-Informed Hybrid Verbalizer)** for Chronos-T5 and ESM-2 SAEs.

---

## Unavailable / Pending Repositories (Noted for Completeness)
- **DAO (`https://github.com/yamanoko/dao`)**: Checked; repository currently contains only a placeholder README (`coming soon...`). Architecture details (projector + placeholder injection) are fully documented in `papers/2611.28621_DAO_Diffusion_Activation_Oracle.pdf` and can be implemented directly atop `code/activation_oracles/`.
- **SAEVerbalizer (`2608.13538`)**: No public GitHub URL in the August 2026 arXiv preprint; its complete algorithm (Eqs. 1–3: norm-matched additive injection, partial downstream fine-tuning $l > L_{\text{inj}}$, affine adapter) is straightforward to implement in PyTorch using `code/activation_oracles/`.
