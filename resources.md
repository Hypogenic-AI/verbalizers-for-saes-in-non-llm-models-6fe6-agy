# Resources Catalog: Verbalizers for SAEs in Non-LLM Models

## Summary

This document catalogs all literature, datasets, public pretrained non-LLM SAE checkpoints, and reference code repositories gathered for researching **Verbalizers for SAEs in non-LLM Models**. All local resources have been verified for integrity; large dataset and checkpoint files are excluded from git via `datasets/.gitignore` while reproducible download instructions and small sample files are retained.

---

## 1. Papers (`papers/`)

Total papers downloaded: **14** (see [papers/README.md](papers/README.md) for full details and abstracts).

| # | Title | Authors | Year | File | Key Info |
|---|---|---|---|---|---|
| 1 | SAEVerbalizer: Generating Explanations for SAE Features via Representation Verbalization | Meng et al. | 2026 | [2608.13538_SAEVerbalizer.pdf](papers/2608.13538_SAEVerbalizer.pdf) | Norm-matched decoder-direction injection, downstream fine-tuning, affine cross-model adapter, joint/reversal interventions |
| 2 | Interpreting Diffusion Model Activations in Natural Language (DAO) | Yamamoto et al. | 2026 | [2611.28621_DAO_Diffusion_Activation_Oracle.pdf](papers/2611.28621_DAO_Diffusion_Activation_Oracle.pdf) | First non-LLM Activation Oracle (cross-modal projector from diffusion activations to LLM decoder) |
| 3 | Activation Oracles: Training and Evaluating LLMs as General-Purpose Activation Explainers | Karvonen et al. | 2025/26 | [2512.15674_Activation_Oracles.pdf](papers/2512.15674_Activation_Oracles.pdf) | Diversified LatentQA training, `?` placeholder injection, strong OOD generalization incl. SAE features |
| 4 | LatentQA: Teaching LLMs to Decode Activations into Natural Language | Pan et al. | ICLR 2026 | [2412.08686_LatentQA.pdf](papers/2412.08686_LatentQA.pdf) | Foundational Latent Interpretation Tuning (LIT) for reading & steering activations |
| 5 | Faithful Activation Verbalization (AVPO) | Zhao et al. | 2026 | [2609.34033_Faithful_Activation_Verbalization.pdf](papers/2609.34033_Faithful_Activation_Verbalization.pdf) | Q-Former cross-attention adapter + DPO faithfulness rewards reducing verbalizer hallucinations |
| 6 | Dissecting Chronos: SAEs Reveal Causal Feature Hierarchies in Time Series Foundation Models | Mishra | ICLR 2026 Wkshp | [2603.10071_Dissecting_Chronos_TimeSeries_SAEs.pdf](papers/2603.10071_Dissecting_Chronos_TimeSeries_SAEs.pdf) | TopK SAEs on Chronos-T5; 100% causal relevance ($\Delta\text{CRPS}>0$); 11-concept synthetic suite + ETT; 82.8% unlabeled |
| 7 | TSAE: Structured SAEs for Interpreting Time-Series Forecasting Models | Liu & Xie | 2026 | [2610.04925_TSAE_TimeSeries_SAEs.pdf](papers/2610.04925_TSAE_TimeSeries_SAEs.pdf) | Structured time-series SAE + 6-axis TSEVAL protocol on PatchTST & ETT |
| 8 | TimeSAE: Causal Sparse Decoding for Faithful Explanations of Black-Box Time Series Models | Oublal et al. | ICML 2026 | [2601.09776_TimeSAE.pdf](papers/2601.09776_TimeSAE.pdf) | JumpReLU SAE with causal counterfactual & compositional faithfulness on 8 TS datasets |
| 9 | InterPLM: Discovering Interpretable Features in Protein Language Models via SAEs | Simon & Zou | Nat. Meth. 2025 | [2412.12101_InterPLM_Protein_SAEs.pdf](papers/2412.12101_InterPLM_Protein_SAEs.pdf) | Public ESM-2 SAEs (10,240 features/layer), Swiss-Prot domain-F1 eval, Claude auto-interp & steering |
| 10 | SAEs Reveal Interpretable Structure in Small Gene Language Models | Guan et al. | AI4X 2025 | [2507.07486_Small_Gene_LM_SAEs.pdf](papers/2507.07486_Small_Gene_LM_SAEs.pdf) | 32x SAEs on HyenaDNA-small-32k uncovering nucleotide & JASPAR TFBS features |
| 11 | Language Models Can Explain Visual Features via Steering | Ferrando et al. | CVPR 2026 | [2603.22593_Explain_Visual_Features_Steering.pdf](papers/2603.22593_Explain_Visual_Features_Steering.pdf) | Causal Steering & hybrid Steering-informed Top-k SAE feature explanation for vision encoders |
| 12 | Automatically Interpreting Millions of Features in LLMs (`delphi`) | Paulo et al. | ICML 2025 | [2410.13928_AutoInterp_Millions_Features.pdf](papers/2410.13928_AutoInterp_Millions_Features.pdf) | Detection, fuzzing, simulation, surprisal, embedding, and intervention scoring |
| 13 | Descriptive Collision in SAE Auto-Interpretability | McCann | 2026 | [2605.12874_Descriptive_Collision.pdf](papers/2605.12874_Descriptive_Collision.pdf) | Formalizes descriptive collision; introduces discrimination & collision-adjusted detection scoring |
| 14 | Scoring Explanations Without Reading Them: Structural Shortcuts in Auto-Interp Evaluation | Chen | 2026 | [2610.37676_Structural_Shortcuts_AutoInterp.pdf](papers/2610.37676_Structural_Shortcuts_AutoInterp.pdf) | Exposes crop/mark shortcuts; mandates random-offset windows, shuffled controls & rule baselines |

---

## 2. Datasets & Public Pretrained SAEs (`datasets/`)

Total datasets/checkpoint bundles downloaded: **5** (see [datasets/README.md](datasets/README.md) for full schemas, download scripts, and sample snippets in `datasets/samples/`).

| Name | Source | Size | Task / Domain | Location | Notes |
|---|---|---|---|---|---|
| **ETT Benchmark** (`ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`) | GitHub (`zhouhaoyi/ETDataset`) | 24.1 MB (17.4k–69.7k rows × 8 cols, 0 nulls) | Real-world time-series forecasting & SAE causal ablation | `datasets/ett/` | Primary real TS data for Chronos-T5 SAE fitting & $\Delta\text{CRPS}$ steering eval |
| **TimeSeriesExam1** | HuggingFace (`AutonLab/TimeSeriesExam1`) | 8.9 MB (746 rows, len=1024) | Concept-labeled time series (5 categories: cycles, trends, anomalies, noise, causality) | `datasets/timeseries_exam/` | External OOD concept evaluation for time-series SAE verbalizers |
| **InterPLM ESM-2-8M Public SAEs** | HuggingFace (`Elana/InterPLM-esm2-8m`) | 158 MB (6 layers × 26.3 MB, `ae_normalized.pt`) | Pretrained public SAEs (10,240 features/layer) on `esm2_t6_8M_UR50D` | `datasets/interplm_esm2_8m_sae/` | Ready-to-verbalize public non-LLM SAE (Layer 4 is paper reference) |
| **SwissProtCLAP** | HuggingFace (`vinesmsuic/SwissProtCLAP`) | 175.1 MB (541,159 proteins) | Protein amino-acid sequences paired with curated Swiss-Prot natural-language descriptions | `datasets/swissprot_clap/` | Subsample 5k–20k proteins for ESM-2/InterPLM feature activation & GT description eval |
| **Nucleotide Transformer Genomic Subset** | HuggingFace (`InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`) | 17.6 MB (3 tasks: `promoter_tata`, `enhancers`, `splice_sites_all`) | Optional genomic DNA sequence classification / regulatory motif benchmark | `datasets/genomic_nt_subset/` | Stretch validation resource for DNA LMs (e.g., HyenaDNA / NT-v2-50M) |

---

## 3. Code Repositories (`code/`)

Total repositories cloned: **6** (see [code/README.md](code/README.md) for entry points and usage notes).

| Name | URL | Purpose | Location | Notes |
|---|---|---|---|---|
| **InterPLM** | https://github.com/ElanaPearl/interPLM | ESM-2 SAE loading, Swiss-Prot concept F1, protein LLM auto-interp | `code/interPLM/` | Directly loads `datasets/interplm_esm2_8m_sae/` |
| **Activation Oracles** | https://github.com/adamkarvonen/activation_oracles | Norm-matched activation injection (`?` placeholders) + LoRA verbalizer training | `code/activation_oracles/` | Core codebase to adapt for Direction 2 cross-modal projector verbalizer |
| **LatentQA** | https://github.com/aypan17/latentqa | Latent Interpretation Tuning (LIT) & gradient steering | `code/latentqa/` | Reference for activation masking and steering control |
| **Delphi** | https://github.com/EleutherAI/delphi | Automated SAE explanation & scoring (detection, fuzzing, simulation, intervention) | `code/delphi/` | Adapt scorers with Chen (2026) random-offset & McCann (2026) discrimination fixes |
| **Dictionary Learning** | https://github.com/saprmarks/dictionary_learning | TopK / BatchTopK / Gated / JumpReLU SAE trainers | `code/dictionary_learning/` | Use to train TopK SAEs on `amazon/chronos-t5-small` / `chronos-t5-base` |
| **Vision-Interp** | https://github.com/HPAI-BSC/vision-interp | Steering-based & Steering-informed Top-k SAE feature explanation | `code/vision-interp/` | Reference for Direction 3 causal steering-informed verbalizer |

---

## 4. Resource Gathering Notes

### Search Strategy
- Combined targeted arXiv/paper searches across three intersecting literatures: (1) activation/SAE verbalizers (2024–2026), (2) SAEs applied to non-LLM modalities (time series, proteins, genomics, vision), and (3) critical audits of SAE auto-interpretability evaluation (2025–2026).
- Queried HuggingFace Hub directly to locate publicly downloadable non-LLM SAE checkpoints (`Elana/InterPLM-esm2-8m`, `Elana/InterPLM-esm2-650m`, `Goodfire/Evo-2-Layer-26-Mixed`), pretrained non-LLM backbones (`amazon/chronos-t5-*`, `facebook/esm2_t6_8M_UR50D`), and concept-grounded evaluation datasets.

### Selection Criteria
- Prioritized **two complementary non-LLM domains** without native language data:
  1. **Time Series (`Chronos-T5` + fitted TopK SAE)** — continuous numerical modality with exact synthetic ground-truth concepts, real ETT forecasting data, and quantitatively verifiable causal forecast steering.
  2. **Proteins (`ESM-2-8M` + public `InterPLM` SAE)** — discrete biological sequence modality with already-public pretrained SAEs (10,240 features/layer) and 541k Swiss-Prot sequence–description pairs.
- Selected lightweight, standard-PyTorch models and datasets (<200 MB each) that run smoothly on the available DSI Slurm GPU cluster (`general` partition, 31 nodes).

### Challenges Encountered & Workarounds
- **`yamanoko/dao` repo unavailable**: The DAO repository currently holds only a placeholder README (`coming soon...`). *Workaround*: Removed empty clone and cloned `code/latentqa` + `code/activation_oracles`, which provide the exact injection and training infrastructure needed to implement DAO's cross-modal projector from the paper's equations.
- **`SAEVerbalizer` (2608.13538) code not yet public**: The method's norm-matched injection (Eq. 1), downstream partial fine-tuning ($l > L_{\text{inj}}$), and affine/MLP adapter (Eq. 2–3) are fully specified and easily built atop `code/activation_oracles/`.
- **Compute environment**: Login node has no local GPU (`nvidia-smi` unavailable), but Slurm (`sbatch` on `general` partition) has 31 GPU nodes available for the experiment runner phase (follow `.agents/skills/dsi-slurm-native/SKILL.md`).

---

## 5. Recommendations for Experiment Design

1. **Primary Domains & Models**:
   - **Time Series**: `amazon/chronos-t5-small` ($d=512$, 46M params) with TopK SAEs ($d_{\text{SAE}}=4{,}096, k=32$) trained on mid- and final-encoder layers over synthetic diagnostic series (12+ ground-truth temporal concepts + pairwise compositions) + `datasets/ett/` (`ETTh1`, `ETTm1`), evaluated OOD on `datasets/timeseries_exam/`.
   - **Proteins (Public SAE)**: `facebook/esm2_t6_8M_UR50D` + `datasets/interplm_esm2_8m_sae/layer_4/ae_normalized.pt` (10,240 features) evaluated on a stratified 5k–10k subset of `datasets/swissprot_clap/`.
2. **Three Core Verbalizer Directions to Implement & Compare**:
   - **Direction 1 (Behavioral ICL / Few-Shot Verbalizer)**: Compare raw-input zero-shot vs. structured domain summaries (TS: stats, trend slope, FFT peaks, changepoints, volatility; Protein: sequence motifs, consensus residues, physicochemical properties) vs. few-shot ICL + contrastive negative exemplars.
   - **Direction 2 (Cross-Modal Latent SAE Verbalizer)**: Train a lightweight MLP/linear projector $P_\phi: \mathbb{R}^{d_{\text{non-LLM}}} \to \mathbb{R}^{d_{\text{LLM}}}$ + LoRA/partial downstream fine-tuning on a local LLM verbalizer (e.g., `Qwen/Qwen2.5-7B-Instruct` or `Qwen2.5-3B-Instruct`), taking SAE decoder directions $w_{\text{dec}, i}$ (and optionally pooled activating states) as input, trained on a subset of labeled features and tested on **held-out unseen features**, **joint compositional injection**, and **direction reversal**.
   - **Direction 3 (Causal / Steering-Informed Hybrid Verbalizer)**: Measure each feature's causal output effect (Chronos forecast shift $\Delta\hat{y}$ under feature steering on neutral/real windows; ESM-2 logit shifts) and feed causal signatures alone and combined with behavioral summaries into the verbalizer.
3. **Evaluation Suite (Shortcut-Proof & Collision-Aware)**:
   - Report all four axes: (1) Ground-Truth Concept Accuracy / Semantic Similarity, (2) Random-Offset Natural-Window Detection Score *alongside shuffled-explanation and explanation-free rule controls*, (3) Nearest-Neighbor Discrimination & Descriptive Collision Rate, and (4) Causal Steering Fidelity.
4. **Environment Dependencies to Add in Experiment Phase**:
   - Use `uv add --project .` inside `.venv` to install `torch`, `transformers`, `peft`, `accelerate`, `chronos-forecasting`, `scipy`, `scikit-learn`, `matplotlib`, `sentence-transformers` (plus `vllm` or API client if desired for fast LLM verbalizer inference/judging).
