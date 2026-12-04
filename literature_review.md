# Literature Review: Verbalizers for Sparse Autoencoders in Non-LLM Models

## 1. Research Area Overview

Sparse Autoencoders (SAEs) decompose superposed neural representations into sparse, overcomplete dictionaries of putatively monosemantic features. While SAE feature interpretation has matured rapidly for Large Language Models (LLMs)—evolving from behavioral top-activating text summarization (*Delphi*, Paulo et al., 2025) to direct representation-space verbalization (*LatentQA*, Pan et al., 2026; *Activation Oracles*, Karvonen et al., 2026; *SAEVerbalizer*, Meng et al., 2026)—**verbalizing SAE features in non-LLM domains without native language data** (such as time series, proteins, and genomics) remains largely unsolved.

Two fundamental barriers separate non-LLM SAE verbalization from LLM auto-interpretability:
1. **Behavioral Modality Gap**: Top-activating inputs are numerical waveforms (`[0.12, 0.45, ...]`), amino acid chains (`MVRLF...`), or DNA sequences (`ATCG...`), not readable prose. Standard LLM explainers struggle to infer temporal dynamics, spectral patterns, or biophysical motifs from raw tokens without structured domain representations, few-shot demonstrations, or external metadata.
2. **Representation-Space Gap**: Non-LLM SAE decoder directions $w_{\text{dec}, i} \in \mathbb{R}^{d_{\text{non-LLM}}}$ reside in an alien latent space that shares neither vocabulary nor token-level alignment with any verbalizer LLM. Unlike *SAEVerbalizer* (same LLM or token-aligned cross-LLM affine adapter), cross-modal verbalization requires either projecting non-LLM decoder/activation vectors into an LLM's injection space (*DAO*, Yamamoto et al., 2026) or grounding explanations in structured behavioral and causal-intervention signatures (*Vision-Interp*, Ferrando et al., 2026).

Meanwhile, recent methodological audits reveal severe failure modes in standard SAE explanation evaluation—namely **descriptive collision** (McCann, 2026) and **structural evaluation shortcuts** (Chen, 2026)—creating an urgent need for preliminary, shortcut-proof evaluation protocols tailored to non-LLM SAE verbalizers.

---

## 2. Key Papers

### Pillar A: Activation Verbalizers & Representation-Space Explainers

#### 1. SAEVerbalizer: Generating Explanations for Sparse Autoencoder Features via Representation Verbalization
- **Authors**: Weihan Meng, Hongzhu Guo, Yi Jing, Dewen Liu, Zijun Yao, Xiaozhi Wang, Lei Hou, Juanzi Li (2026, `arXiv:2608.13538`)
- **Key Contribution**: Directly verbalizes SAE features from their decoder directions $v_f \in \mathbb{R}^D$ without corpus-scale example retrieval.
- **Methodology**: Norm-matched additive injection at layer $L_{\text{inj}}$ over a fixed prompt's injection span: $h'_{b,s} = h_{b,s} + \alpha \bar{n}_b \hat{v}_{f_b}$, where $\bar{n}_b$ is the mean span activation norm. Only downstream layers ($l > L_{\text{inj}}$) are fine-tuned on filtered Neuronpedia feature–explanation pairs. For cross-LLM transfer, an affine adapter $A(x) = Wx + b$ trained via MSE on token-aligned hidden states maps source directions via $W v^{(s)}_f$.
- **Results**: Best 27B-L16 model achieves 52.3% / 80.5% / 56.1% Reference Agreement (GTS/LIG/GG), transfers zero-shot across SAE widths (262k $\to$ 65k: 64.4% GTS), improves 1B-L7 via 27B adapter transfer, and exhibits compositional joint injection and coherent sign-reversal shifts.
- **Code Available**: Not publicly released; fully specified in Equations 1–3.
- **Relevance**: Blueprint for our fine-tuned decoder-direction verbalizer; highlights the core open challenge when source and verbalizer models share *no* token alignment (non-LLM $\to$ LLM).

#### 2. Interpreting Diffusion Model Activations in Natural Language (DAO)
- **Authors**: Yukinori Yamamoto, Kotaro Yoshida, Ryotaro Shimizu (2026, `arXiv:2611.28621`)
- **Key Contribution**: First cross-modal Activation Oracle extending LatentQA to a non-LLM modality (latent diffusion models).
- **Methodology**: Trains a lightweight convolutional/projection adapter $G_\phi$ mapping spatial DM activations into $P$ soft tokens injected at `?` placeholder positions in a decoder LLM, trained on 2.5M QA pairs over 500k activation samples. Enables open-ended QA, gradient-based LoRA steering, and attribution patching.
- **Results**: Outperforms a larger VLM reading decoded intermediate images across all denoising steps and beats VLM-based steering baselines.
- **Code Available**: Placeholder repo (`github.com/yamanoko/dao`, coming soon).
- **Relevance**: Proves cross-modal projection from a non-LLM representation space into a verbalizer LLM is viable and preserves activation geometry.

#### 3. Activation Oracles (AO) & LatentQA
- **Authors**: Karvonen et al. (2025/2026, `arXiv:2512.15674`); Pan, Chen, & Steinhardt (ICLR 2026, `arXiv:2412.08686`)
- **Key Contribution**: Generalist natural-language decoders over activations via norm-matched placeholder injection (`Layer l: ? ? ? <question>`) and diversified multi-task training (system-prompt QA, binary classification, self-supervised context prediction).
- **Results**: AOs generalize far out-of-distribution (recovering hidden fine-tuned knowledge and SAE feature semantics), matching or exceeding white-box baselines on 4/4 auditing tasks.
- **Code Available**: Yes (`code/activation_oracles`, `code/latentqa`).
- **Relevance**: Provides reusable PyTorch injection hooks and LoRA fine-tuning recipes for our Direction 1 verbalizer.

#### 4. Faithful Activation Verbalization (AVPO)
- **Authors**: Haiyan Zhao et al. (2026, `arXiv:2609.34033`)
- **Key Contribution**: Uses a Q-Former cross-attention adapter + two-stage text inversion with Direct Preference Optimization (DPO) rewards for gist/detail recovery and anchor F1 to cut verbalizer hallucinations (+17.1 pp gist, +9.3 pp detail).
- **Relevance**: Informs Q-Former/MLP adapter choices and underscores why hallucination/faithfulness must be audited explicitly.

#### 5. Language Models Can Explain Visual Features via Steering
- **Authors**: Javier Ferrando et al. (CVPR 2026, `arXiv:2603.22593`)
- **Key Contribution**: Explains vision-encoder TopK SAE features ($d_{\text{SAE}} = 8{,}192$) by causally steering the vision encoder with $\alpha W_{\text{dec}}[i,:]$ on an empty image, and introduces **Steering-informed Top-k** (hybrid causal + top-activating examples), achieving state-of-the-art explanation quality across four metrics.
- **Code Available**: Yes (`code/vision-interp`).
- **Relevance**: Direct inspiration for our Direction 3 (causal output-effect / steering-informed hybrid verbalizer for Chronos-T5 and ESM-2 SAEs).

---

### Pillar B: SAEs in Non-LLM Scientific & Time-Series Domains

#### 6. Dissecting Chronos: Sparse Autoencoders Reveal Causal Feature Hierarchies in Time Series Foundation Models
- **Authors**: Anurag Mishra (ICLR 2026 TSALM Workshop, `arXiv:2603.10071`)
- **Key Contribution**: First SAE analysis of a time-series foundation model (**Chronos-T5-Large**, 710M, 4,096 discrete value bins).
- **Methodology**: TopK SAEs ($d_{\text{SAE}} = 8 \times d_{\text{model}} = 8{,}192$, $k=64$) across 6 layers. Evaluates on a **synthetic diagnostic suite** (11 concepts: trend $\uparrow/\downarrow$, seasonality, level shift $\uparrow/\downarrow$, frequency high/low, volatility high/low, noise, unknown) and **ETT** (`ETTh1/ETTm1`) via single-feature and progressive ablation ($\Delta\text{CRPS}$).
- **Results**: 100% of 392 ablated features yield strictly positive $\Delta\text{CRPS}$ (confirming causal relevance). Mid-encoder (block 11) is a causally critical change-detection hub (max $\Delta\text{CRPS}=38.61$); final encoder (block 23) has richest taxonomy coverage (59.8% labeled). Crucially, **82.8% of features globally remain `unknown`** under heuristic correlation labeling!
- **Relevance**: Motivates using Chronos-T5 + TopK SAEs as our primary fitted non-LLM testbed—and directly exposes the labeling bottleneck that natural-language verbalizers can solve.

#### 7. TSAE: Structured Sparse Autoencoders for Interpreting Time-Series Forecasting Models
- **Authors**: Baoxi Liu, Yi Xie (2026, `arXiv:2610.04925`)
- **Key Contribution**: Structured time-series SAE (shared + variable-routed private dictionaries, gated detection–magnitude separation, conditional temporal continuity) on frozen PatchTST across `ETTh1`, `ETTh2`, `ETTm1`, plus the **TSEVAL** 6-axis evaluation protocol (hidden reconstruction, forecast consistency NFRE, feature purity, physical calibration, forecast sensitivity, intervention).
- **Results**: Reduces NFRE by 4.3–26.4% vs. 4 baseline SAEs; reveals that reconstruction fidelity alone does not guarantee semantic or physical interpretability.
- **Relevance**: Supplies ETT benchmarks and physical-calibration / forecast-sensitivity metrics for evaluating time-series SAE verbalizers.

#### 8. TimeSAE: Causal Sparse Decoding for Faithful Explanations of Black-Box Time Series Models
- **Authors**: Khalid Oublal et al. (ICML 2026, `arXiv:2601.09776`)
- **Key Contribution**: JumpReLU SAE with counterfactual contrastive loss and compositional consistency for OOD-faithful time-series concept explanations across 8 datasets (including ETT and synthetic series).
- **Relevance**: Establishes causal faithfulness and compositionality principles for time-series concept evaluation.

#### 9. InterPLM: Discovering Interpretable Features in Protein Language Models via Sparse Autoencoders
- **Authors**: Elana Simon, James Zou (Nature Methods 2025, `arXiv:2412.12101`)
- **Key Contribution**: Trains and publicly releases SAEs ($32\times$ expansion, 10,240 features/layer) across all layers of **ESM-2-8M** and **ESM-2-650M**.
- **Methodology & Results**: Up to 2,548 SAE features/layer align with 143 known Swiss-Prot biological concepts (vs. only 46 raw neurons across 15 concepts), evaluated via per-amino-acid precision and per-domain recall (domain-level F1). Also prompts Claude-3.5-Sonnet with Swiss-Prot metadata + activating regions to auto-interpret unannotated features, and validates via steering. Randomized-PLM SAEs recover only single amino acids, not complex biology (vital negative control!).
- **Code & Checkpoints Available**: Yes (`code/interPLM`, `Elana/InterPLM-esm2-8m` downloaded to `datasets/interplm_esm2_8m_sae/`).
- **Relevance**: Ideal **secondary validation domain with existing public SAEs**, paired with `vinesmsuic/SwissProtCLAP` (541k protein sequences + functional descriptions).

#### 10. Sparse Autoencoders Reveal Interpretable Structure in Small Gene Language Models
- **Authors**: Haoxiang Guan, Jiyan He, Jie Zhang (AI4X 2025, `arXiv:2507.07486`)
- **Key Contribution**: Fits $32\times$ SAEs (8,192 features) on Layer 3 of **HyenaDNA-small-32k**, recovering nucleotide-specific (F1 up to 0.687) and JASPAR TFBS motif features (C2H2 zinc finger, MADS-box; F1 0.46–0.58, precision up to 0.836).
- **Relevance**: Confirms even small genomic LMs yield interpretable SAE features; informs our optional genomic subset (`datasets/genomic_nt_subset/`).

---

### Pillar C: Automated Interpretability Evaluation & Pitfalls

#### 11. Automatically Interpreting Millions of Features in LLMs (`delphi`)
- **Authors**: Gonçalo Paulo, Alex Mallen, Caden Juang, Nora Belrose (ICML 2025, `arXiv:2410.13928`)
- **Key Contribution**: Open-source auto-interp pipeline introducing five scalable scoring metrics: **detection** (binary classification of active vs. inactive contexts), **fuzzing** (judging highlighted active tokens), **surprisal**, **embedding**, and **intervention scoring**.
- **Code Available**: Yes (`code/delphi`).

#### 12. Descriptive Collision in SAE Auto-Interpretability
- **Authors**: Jordan F. McCann (2026, `arXiv:2605.12874`)
- **Key Contribution**: Shows 82.1% of human-annotated SAE features share an annotation with another feature (mean reuse 3.07×; "plural nouns" labels 101 features). Proves detection scoring is **invariant to collision** and introduces **discrimination scoring** (distinguishing target feature $f$ from neighbor features $g$ using $e_f$) and **collision-adjusted detection**.
- **Relevance**: Critical for non-LLM SAEs, where naive verbalizers easily collapse into generic labels like `"seasonal pattern"` or `"alpha helix"` for dozens of distinct features!

#### 13. Scoring Explanations Without Reading Them: Structural Shortcuts in Auto-Interp Evaluation Data
- **Authors**: Xupeng Chen (2026, `arXiv:2610.37676`)
- **Key Contribution**: Demonstrates that explanation-free heuristic rules reading only window cropping/highlighting cues achieve **0.969–0.979 balanced accuracy** on Neuronpedia/delphi fuzzing items (beating LLM scorers at 0.838). Prescribes mandatory remedies: **random-offset natural windows**, **shuffled-explanation controls**, and **explanation-free baseline reporting**.
- **Relevance**: Directly governs how we construct our preliminary non-LLM verbalizer evaluation benchmark so our scores measure true explanation quality rather than window-centering artifacts.

---

## 3. Research Direction Budget & Scoring (Phase 1 Selection)

Per the Direction Budget policy, we enumerated 6 plausible research directions for verbalizing non-LLM SAEs, scored each on a 1–5 scale across four criteria, and retained the **top 3 directions** for implementation and experimentation.

| # | Research Direction | Lit. Evidence | Hypothesis Fit | Info Gain | Feasibility | **Total (/20)** | Decision |
|---|---|---|---|---|---|---|---|
| **D1** | **In-Context / Few-Shot Structured Behavioral Verbalizer** (raw tokens vs. statistical/spectral/motif descriptors + few-shot exemplars + contrastive/negative examples) | 4.5 | 5.0 | 4.5 | 5.0 | **19.0** | **KEEP (#1)** |
| **D2** | **Cross-Modal Representation-Space SAE Verbalizer** (trainable MLP/linear projector mapping non-LLM SAE decoder direction $w_{\text{dec}, i}$ + pooled activating hidden states into a frozen/LoRA LLM verbalizer, extending *SAEVerbalizer* / *DAO*; tested on held-out features, joint injection & sign reversal) | 5.0 | 5.0 | 5.0 | 4.0 | **19.0** | **KEEP (#2)** |
| **D3** | **Causal / Steering-Informed Hybrid Verbalizer + Shortcut-Proof Multi-Axis Evaluation** (combine top-activating behavioral summaries with causal feature-steering output shifts—e.g., Chronos forecast $\Delta\hat{y}$ or ESM-2 logit shifts—and benchmark all verbalizers on GT concept F1/similarity, shortcut-proof detection, neighbor discrimination, and causal fidelity) | 4.5 | 5.0 | 5.0 | 4.5 | **19.0** | **KEEP (#3)** |
| D4 | *Genomics-scale Evo 2 (7B/40B) + Goodfire Evo-2 SAE Verbalization* | 4.0 | 4.5 | 4.0 | 2.0 | **14.5** | **PRUNED** — Evo 2 requires specialized StripedHyena2/FP8 H100 infrastructure; Chronos-T5 (fitted SAE) + InterPLM ESM-2-8M (public SAE) deliver cleaner cross-domain coverage at $10\times$ lower compute risk. |
| D5 | *Two-Stage Input-Reconstruction DPO Inverter (AVPO-style, 2609.34033)* | 4.0 | 3.5 | 3.5 | 2.5 | **13.5** | **PRUNED** — Raw float series and amino-acid strings have no natural-language "source text" to invert directly, making lexical-anchor DPO ill-posed without an intermediate symbolic summary (already covered by D1/D2). |
| D6 | *End-to-End Unsupervised Natural Language Autoencoder / Retraining Target Non-LLM* | 3.5 | 2.5 | 3.5 | 2.0 | **11.5** | **PRUNED** — Modifies/retrains the base non-LLM rather than explaining SAEs of a fixed pretrained non-LLM; prohibitive training cost. |

---

## 4. Common Methodologies, Baselines & Evaluation Metrics

### Non-LLM Models & SAEs (Two Complementary Domains)
1. **Primary Fitted Domain — Time Series (`amazon/chronos-t5-small` or `chronos-t5-base`)**: Fit TopK SAEs ($8\times$ expansion, $k=32$ or $64$, using `code/dictionary_learning/`) on mid- and final-encoder residual streams over a rich synthetic diagnostic suite (11+ known generative concepts + compositions) and real ETT (`ETTh1`, `ETTh2`, `ETTm1`) + `TimeSeriesExam1` windows.
2. **Secondary Public-SAE Domain — Proteins (`facebook/esm2_t6_8M_UR50D` + public `Elana/InterPLM-esm2-8m` Layer 4 SAE)**: 10,240 pretrained sparse features (`datasets/interplm_esm2_8m_sae/`), paired with `SwissProtCLAP` protein sequences and functional descriptions (`datasets/swissprot_clap/`).

### Standard Baselines to Compare
- **Raw-Input Zero-Shot LLM**: Feed raw numeric series or raw amino-acid substrings of top-$k$ activating examples directly to an LLM (measures the baseline modality gap).
- **Random / Shuffled Explanation Control**: Permute explanations across features (mandatory lower bound from Chen, 2026).
- **Explanation-Free Structural Rule**: Rule reading only window positions/activation mask counts without reading the explanation (mandatory shortcut audit from Chen, 2026).
- **Nearest-Neighbor / Linear Probe Concept Classifier**: Supervised baseline over decoder directions $w_{\text{dec}, i}$ (tests whether latent verbalizer exceeds closed-set classification).
- **Randomized-Backbone SAE Control** (InterPLM): Verify verbalizer sensitivity to genuinely learned features vs. trivial token/bin identity features.

### Recommended Multi-Axis Evaluation Metrics
1. **Ground-Truth Concept Alignment (Controlled & Real)**:
   - *Time Series*: Concept classification accuracy / Macro-F1 and LLM-judge / embedding cosine similarity against known synthetic generative concepts (and `TimeSeriesExam1` tags).
   - *Proteins*: Semantic similarity & LLM-judge agreement against Swiss-Prot functional descriptions / InterPLM concept annotations (domain-level F1).
2. **Shortcut-Proof Detection / Simulation Scoring** (*Delphi* + Chen 2026 fixes):
   - Binary detection balanced accuracy and simulation correlation on **random-offset natural windows** (never peak-centered!), explicitly reported alongside the **shuffled-explanation control** and **explanation-free baseline**.
3. **Discrimination / Collision-Adjusted Score** (McCann, 2026):
   - Pair each feature $f$'s explanation $e_f$ with its nearest-neighbor SAE features (by decoder cosine similarity $\cos(w_{\text{dec}, f}, w_{\text{dec}, g})$) and measure whether a scorer can distinguish $f$'s activating inputs from $g$'s activating inputs using $e_f$, plus lexical/semantic collision rate across features.
4. **Causal / Steering Fidelity** (*Dissecting Chronos*, *Vision-Interp*, *SAEVerbalizer*):
   - *Chronos-T5*: Steer feature $f$ on neutral/flat or held-out context windows ($z_f \leftarrow +\alpha$) and measure whether the quantitative forecast shift ($\Delta\text{slope}$, $\Delta\text{level}$, $\Delta\text{variance}$, $\Delta\text{spectral power}$) matches the direction/concept stated by the verbalizer!
   - *Latent Verbalizer Interventions*: Test joint injection ($w_a + w_b$) for compositional verbalization and direction reversal ($-w_a$) for semantic shift.

---

## 5. Gaps, Opportunities & Concrete Recommendations for Experiment Runner

- **Key Research Gap**: No published work systematically compares **behavioral/few-shot ICL verbalizers (D1)**, **cross-modal representation-space fine-tuned verbalizers (D2)**, and **causal steering-informed hybrid verbalizers (D3)** on non-LLM SAEs, nor audits them under **collision-aware and shortcut-proof evaluation**.
- **Immediate Action Plan for Experiment Runner**:
  1. **Setup on DSI Slurm GPU (`general` partition)**: Install `torch`, `transformers`, `peft`, `chronos-forecasting`, `scipy`, `scikit-learn`, `sentence-transformers` in `.venv`.
  2. **Chronos-T5 SAE Pipeline**: Extract mid- & final-encoder activations of `amazon/chronos-t5-small` (fast, $d=512$) on a deterministic synthetic diagnostic generator (12+ temporal concepts + multi-concept compositions) + `ETTh1/ETTm1` + `TimeSeriesExam1`, and fit TopK SAEs ($d_{\text{SAE}}=4096, k=32$).
  3. **InterPLM ESM-2 Public SAE Pipeline**: Load `datasets/interplm_esm2_8m_sae/layer_4/ae_normalized.pt` on `facebook/esm2_t6_8M_UR50D` over a stratified 5k–10k protein subset of `datasets/swissprot_clap/`.
  4. **Implement & Compare Verbalizer Families (D1, D2, D3)** using an open-weight local LLM backbone (e.g., `Qwen/Qwen2.5-7B-Instruct` or `Qwen/Qwen2.5-3B-Instruct` for fast LoRA + projector training on 1–2 GPUs) plus optional API/stronger LLM judge for scoring.
  5. **Run Full 4-Axis Shortcut-Proof Evaluation** (GT alignment, random-offset detection vs. shuffled & explanation-free controls, neighbor discrimination / collision rate, and causal steering fidelity) across held-out features, including compositional injection and cross-SAE transfer tests.
