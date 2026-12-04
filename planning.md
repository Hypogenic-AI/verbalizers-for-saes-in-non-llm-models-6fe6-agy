# Research Plan: Verbalizers for Sparse Autoencoders in Non-LLM Models

## 1. Motivation & Novelty Assessment

### Why This Research Matters
Sparse Autoencoders (SAEs) have emerged as a leading tool for decomposing superposed neural representations into interpretable features across non-language scientific models—including time-series foundation models (Chronos-T5), protein language models (ESM-2), and genomic sequence models (HyenaDNA). However, while LLM SAE interpretation has scaled to millions of features via automated text summarizers and latent activation verbalizers, **explaining SAE features in non-LLM domains without native language data remains a severe bottleneck**: for example, 82.8% of Chronos-T5 SAE features remain unlabeled (`unknown`) under heuristic correlation rules (*Dissecting Chronos*, Mishra 2026), and protein SAE annotation in *InterPLM* (Simon & Zou, 2025) relies heavily on pre-existing curated Swiss-Prot database tags. Scalable, faithful natural-language verbalizers for non-LLM SAEs would unlock mechanistic auditing, scientific hypothesis discovery, and causal steering across time-series, biological, and physical foundation models.

### Gap in Existing Work
Based on our literature review (`literature_review.md`), three critical gaps remain unaddressed:
1. **No systematic comparison across verbalization paradigms in non-LLM domains**: Prior work explores either behavioral prompting on curated metadata (*InterPLM*), direct latent verbalization in same-modality LLMs (*SAEVerbalizer*, *Activation Oracles*) or vision/diffusion (*DAO*), or causal steering in vision (*Vision-Interp*), but no study compares **behavioral/few-shot ICL (D1)**, **cross-modal representation-space fine-tuning (D2)**, and **causal steering-informed verbalization (D3)** on the same non-LLM SAEs and LLM backbone.
2. **Alien representation-space gap without token alignment**: Unlike *SAEVerbalizer*'s cross-LLM affine transfer (which requires token-aligned hidden states), non-LLM SAEs (continuous numerical waveforms, amino acid chains) share no vocabulary or token alignment with any verbalizer LLM. Whether a lightweight cross-modal projector trained on a subset of non-LLM SAE decoder directions can generalize to held-out features—and preserve algebraic structure under compositional addition ($w_a + w_b$) and sign reversal ($-w_a$)—remains untested in time-series and protein SAEs.
3. **Shortcut-prone and collision-blind evaluation**: Recent audits prove that standard *Delphi* fuzzing/detection evaluations suffer from severe structural shortcuts (0.97+ accuracy without reading explanations; Chen, 2026) and descriptive collision (82% shared labels; McCann, 2026). No preliminary shortcut-proof, collision-aware, and causally grounded evaluation benchmark exists for non-LLM SAE verbalizers.

### Our Novel Contribution
We present the first systematic feasibility study, cross-paradigm benchmark, and shortcut-proof evaluation framework for **verbalizing SAE features in non-LLM domains without native language data**, spanning both a **newly fitted TopK SAE** on a time-series foundation model (`amazon/chronos-t5-small`) and a **public pretrained SAE** on a protein language model (`facebook/esm2_t6_8M_UR50D` + `InterPLM` Layer 4). Specifically, we:
1. Quantify the **behavioral modality gap** between raw non-LLM inputs and structured domain descriptors + contrastive few-shot ICL (D1).
2. Design and test a **cross-modal representation-space SAE verbalizer (D2)** using a trainable MLP projector with norm-matched placeholder injection + LoRA downstream fine-tuning into `Qwen/Qwen2.5-7B-Instruct`, evaluating zero-retrieval generalization to held-out features, unseen concept compositions, joint injection ($w_a + w_b$), and sign reversal ($-w_a$).
3. Introduce **causal forecast-steering and logit-steering verbalizers (D3)** combining output-effect signatures with structured behavioral profiles.
4. Establish a **4-axis shortcut-proof evaluation protocol**—Ground-Truth Alignment, Random-Offset Natural-Window Detection (audited against shuffled and explanation-free controls), Nearest-Neighbor Discrimination & Collision Rate, and Causal Steering Fidelity—scored via exact next-token logprobs from an independent, larger judge LLM (`Qwen/Qwen3-14B`).

### Experiment Justification
- **Experiment 1 (Chronos-T5 TopK SAE Fitting & InterPLM Public SAE Profiling)**: Establishes two diverse non-LLM testbeds (continuous numerical waveforms with exact ground-truth concepts + real ETT data; discrete protein sequences with public SAE + Swiss-Prot descriptions) and validates SAE reconstruction, sparsity, and causal relevance before verbalization.
- **Experiment 2 (Direction 1 — Raw vs. Structured Zero-Shot vs. Contrastive Few-Shot ICL)**: Isolates how much structured domain encoding and contrastive few-shot examples overcome the non-LLM behavioral modality gap.
- **Experiment 3 (Direction 2 — Cross-Modal Latent SAE Verbalizer & Algebraic Interventions)**: Tests whether a fine-tuned projector + LoRA LLM can verbalize unseen non-LLM SAE features directly from decoder vectors $w_{\text{dec}, i}$ without any example retrieval, whether it beats a closed-set $k$-NN decoder baseline, and whether algebraic operations ($w_a + w_b$, $-w_a$) induce coherent semantic shifts.
- **Experiment 4 (Direction 3 — Causal Steering-Only & Hybrid Steering-Informed Verbalizer)**: Tests whether quantitative causal steering effects (Chronos forecast $\Delta\hat{y}$; ESM-2 amino-acid logit shifts) provide complementary mechanistic signal beyond activating inputs, especially for ambiguous/real-world features.
- **Experiment 5 (4-Axis Shortcut-Proof & Collision-Aware Evaluation + Shortcut Audit)**: Evaluates all verbalizers and controls on identical held-out features, empirically demonstrating how peak-centered windows inflate explanation-free shortcut accuracy while our random-offset protocol eliminates leakage.

---

## 2. Research Question & Hypothesis Decomposition

**Research Question**: *How effectively can natural-language verbalizers—spanning few-shot in-context learning, cross-modal representation-space fine-tuning, and causal steering-informed prompting—explain SAE features in non-LLM models without native language data, and how should such verbalizers be faithfully evaluated?*

**Testable Sub-Hypotheses**:
- **H1 (Modality Gap & Structured ICL)**: Feeding raw numeric arrays or raw amino-acid strings to an LLM (`Raw Zero-Shot`) yields poor concept alignment and high descriptive collision, whereas structured domain descriptors + contrastive few-shot exemplars (`D1_Struct_FewShot_ICL`) significantly improve all 4 evaluation axes ($p < 0.01$).
- **H2 (Cross-Modal Latent Verbalization Feasibility)**: A lightweight projector mapping non-LLM SAE decoder directions $w_{\text{dec}, i}$ into `Qwen2.5-7B-Instruct` via norm-matched injection + LoRA (`D2_Latent`) generalizes significantly above shuffled controls and matches/exceeds closed-set $k$-NN decoder retrieval on held-out features—with zero inference-time example retrieval—and exhibits non-trivial semantic responsiveness under joint injection ($w_a + w_b$) and sign reversal ($-w_a$).
- **H3 (Causal Steering Complementarity)**: Augmenting behavioral summaries with quantitative causal steering effects (`D3_Hybrid_Steering_ICL`) yields the highest Causal Steering Fidelity and Nearest-Neighbor Discrimination, particularly on real-world/unlabeled ETT and subtle protein features where input-only correlations suffer from descriptive collision.
- **H4 (Evaluation Integrity)**: Naive peak-centered/highlighted detection windows admit high explanation-free shortcut accuracy ($>0.80$), whereas our random-offset natural-window protocol drives explanation-free and shuffled-explanation controls to chance ($\approx 0.50$) while preserving strong discrimination across verbalizer quality tiers.

---

## 3. Direction Budget (Top 3 Retained; 3 Pruned)

Carried forward from `literature_review.md` (scored out of 20 across Literature Evidence, Hypothesis Fit, Information Gain, Feasibility):
- **KEEP D1 (19.0/20)**: In-Context / Few-Shot Structured Behavioral Verbalizer (raw vs. structured descriptors vs. contrastive few-shot ICL).
- **KEEP D2 (19.0/20)**: Cross-Modal Representation-Space Fine-Tuned SAE Verbalizer (MLP projector + norm-matched placeholder injection + LoRA downstream fine-tuning on `Qwen2.5-7B-Instruct`, tested on held-out features + joint/sign-reversal interventions).
- **KEEP D3 (19.0/20)**: Causal / Steering-Informed Hybrid Verbalizer + 4-Axis Shortcut-Proof Evaluation Suite.
- **PRUNED**: D4 Evo-2 7B/40B + Goodfire SAE (14.5/20; specialized FP8/StripedHyena2 infrastructure risk), D5 AVPO input-text DPO inverter (13.5/20; no native source text to invert), D6 End-to-end unsupervised NLA retraining base non-LLM (11.5/20; modifies base model, prohibitive cost).

---

## 4. Proposed Methodology

### Domain 1: Time Series (`amazon/chronos-t5-small` + Fitted TopK SAE)
1. **Corpus Construction (`src/ts_data.py`)**:
   - **Synthetic Diagnostic Suite**: 6,000 deterministic univariate series (length $L=128$, fixed seed=42) covering **12 canonical temporal concepts** (400 series each = 4,800): `upward_linear_trend`, `downward_linear_trend`, `low_freq_seasonality`, `high_freq_oscillation`, `upward_level_shift`, `downward_level_shift`, `positive_spike_anomaly`, `negative_dip_anomaly`, `high_volatility_burst`, `damped_oscillation`, `accelerating_growth`, `white_noise_stationary`; plus **1,200 pairwise composite series** (6 canonical pairs × 200 each) for multi-concept / compositional testing.
   - **Real-World ETT Windows**: 4,000 sliding windows ($L=128$) sampled cleanly from `datasets/ett/{ETTh1,ETTh2,ETTm1}.csv` across all 7 physical channels (strict temporal train/test split to prevent overlap).
   - **External OOD Testbed**: Single-series items from `datasets/timeseries_exam/` (`AutonLab/TimeSeriesExam1`) resampled/cropped to $L=128$ with concept metadata preserved.
2. **TopK SAE Fitting (`src/train_chronos_sae.py`)**:
   - Extract token-level residual stream activations from `amazon/chronos-t5-small` ($d_{\text{model}}=512$) at **Encoder Block 3 (mid)** and **Encoder Block 5 (final)**.
   - Train **TopK SAEs** ($d_{\text{SAE}}=4096$, $8\times$ expansion, $k=32$, unit-norm decoder columns, Adam lr=$3\times10^{-4}$, dead-feature resampling/auxiliary loss) and validate $R^2$ (fraction variance explained), reconstruction MSE, dead-feature rate, and downstream Chronos forecast impact ($\Delta\text{MSE}$ under SAE reconstruction vs. zero ablation).
   - Select active, high-signal features (mean max activation above threshold, firing rate $0.005 < p < 0.25$) and compute **concept selectivity** (correlation / AUC / enrichment against the 12 synthetic concepts + real ETT activation share), partitioning features into **Train Split** (~400 features for D2 training + D1 few-shot pool) and **Held-Out Test Split** (**80 stratified features**: 48 concept-dominant, 16 composite/mixed, 16 real-ETT-dominant features that lack simple synthetic labels!).
3. **Causal Forecast Steering (`src/chronos_steering.py`)**:
   - For every selected feature $f$, inject $+\alpha w_{\text{dec}, f}$ (scaled to $1.5\times$ mean residual norm) at the encoder layer across 8 diverse neutral/flat and real ETT context windows ($L=128$) and generate Chronos-T5 median forecasts (horizon $H=32$).
   - Quantify deterministic forecast deltas vs. unsteered baseline: $\Delta\text{level}$ (mean shift), $\Delta\text{slope}$ (trend shift), $\Delta\text{std}$ (volatility shift), $\Delta\text{low\_freq\_power}$, $\Delta\text{high\_freq\_power}$, $\Delta\text{max\_spike}$, $\Delta\text{min\_dip}$, plus steering consistency across contexts.

### Domain 2: Proteins (`facebook/esm2_t6_8M_UR50D` + Public `InterPLM` Layer 4 SAE)
1. **Activation & Metadata Collection (`src/protein_pipeline.py`)**:
   - Load `facebook/esm2_t6_8M_UR50D` ($d=320$) and the public pretrained SAE `datasets/interplm_esm2_8m_sae/layer_4/ae_normalized.pt` ($d_{\text{SAE}}=10{,}240$, exact InterPLM normalization).
   - Sample **6,000 diverse reviewed proteins** (length 60–380 aa, stratified across distinct functional annotations) from `datasets/swissprot_clap/`, split 4,500 activation-profiling / 1,500 held-out detection-test proteins.
   - Identify active, non-trivial features (firing on 5–500 proteins) and compute: (a) top-activating protein windows, residue frequencies, consensus 3-mer/5-mer motifs, and physicochemical stats (hydrophobicity, net charge, aromaticity, cysteine/proline/glycine enrichment, sequence position bias); (b) ground-truth reference summaries aggregated strictly from Swiss-Prot functional descriptions of top-activating proteins; and (c) **Causal Logit Steering** shifts (injecting $+\alpha w_{\text{dec}, f}$ at Layer 4 across 8 diverse protein contexts and recording the top boosted/suppressed amino-acid output logits and physicochemical class shifts).
   - Split active features with coherent ground-truth Swiss-Prot descriptions into **Train Split** (~400 features) and **Held-Out Test Split** (**80 features**).

### Verbalizer Models (Unified Backbone: `Qwen/Qwen2.5-7B-Instruct`)
All verbalizers produce concise 1–2 sentence natural-language feature explanations (max 90 tokens, greedy decoding `temperature=0.0` for deterministic reproducibility) on the exact same 80 held-out test features per domain:
1. **`B0_Shuffled`** (Control): Random derangement of `D3_Hybrid` explanations across test features.
2. **`B1_ExplainFree_Rule`** (Shortcut Audit Control): Logistic/heuristic rule over window metadata (peak position, activation count, variance) without reading any explanation.
3. **`B2_Raw_ZeroShot`** (D1a Baseline): Top-5 activating raw numerical sequences (TS, subsampled/rounded) or raw 25-aa substrings (Protein) $\to$ `Qwen2.5-7B-Instruct`.
4. **`B3_kNN_Decoder`** (Latent Closed-Set Baseline): Cosine nearest-neighbor in SAE decoder vector space $w_{\text{dec}}$ returning the training feature's reference explanation.
5. **`D1_Struct_ZeroShot`**: Structured statistical/spectral/motif profile of top-5 activating examples $\to$ `Qwen2.5-7B-Instruct`.
6. **`D1_Struct_FewShot_ICL`**: Structured top-5 activating profile + 3 contrastive non-activating examples + 5-shot domain exemplars from train split $\to$ `Qwen2.5-7B-Instruct`.
7. **`D2_Latent_DecoderOnly`**: Cross-modal MLP projector $P_\phi: \mathbb{R}^{d_{\text{non-LLM}}} \to \mathbb{R}^{4 \times d_{\text{LLM}}}$ mapping $w_{\text{dec}, f}$ into 4 `?` placeholder positions via norm-matched additive injection at Layer 1 of `Qwen2.5-7B-Instruct` + LoRA ($r=16, \alpha=32$) on downstream layers $l > 1$. Zero behavioral examples at inference!
8. **`D2_Latent_DecoderPlusAct`**: Same cross-modal architecture taking concatenated $[w_{\text{dec}, f}, \bar{h}_f]$ (decoder direction + mean activating residual state, normalized).
   - *Intervention Suite on D2*: Test **Joint Compositional Injection** ($P_\phi(\text{norm}(w_a + w_b))$) on 30 concept pairs and **Sign Reversal** ($P_\phi(-w_a)$) on 24 directional features (upward $\leftrightarrow$ downward trend, level shift, spike $\leftrightarrow$ dip).
9. **`D3_Steering_Only`**: Quantitative causal steering effect signature alone (with 3-shot format exemplars) $\to$ `Qwen2.5-7B-Instruct`.
10. **`D3_Hybrid_Steering_ICL`**: Structured top-5 behavioral profile + contrastive negatives + quantitative causal steering signature + 5-shot ICL exemplars $\to$ `Qwen2.5-7B-Instruct`.

### 4-Axis Shortcut-Proof & Collision-Aware Evaluation Suite
Independent Judge/Scorer: **`Qwen/Qwen3-14B`** (larger, distinct generation family, `enable_thinking=False`) + **`sentence-transformers/all-MiniLM-L6-v2`** for dense embeddings:
- **Axis 1 (Ground-Truth Alignment)**:
  - Embedding cosine similarity $\cos(E(e_f), E(e_f^{\text{GT}}))$ and `Qwen3-14B` 1–5 semantic agreement score (rescaled to $[0,1]$) against ground-truth synthetic/Swiss-Prot reference descriptions.
  - For Time Series: also exact concept-category accuracy on the 48 single-concept test features + OOD `TimeSeriesExam1` concept consistency.
- **Axis 2 (Shortcut-Proof Detection Scoring)**:
  - Per test feature $f$, sample 4 held-out windows (2 active, 2 inactive) cropped with **uniform random temporal/sequence offsets** (never centered on peak activation, identical length, zero activation highlighting).
  - Compute exact next-token logprob score $s = \text{softmax}(\ell_{\text{YES}}, \ell_{\text{NO}})_{\text{YES}}$ from `Qwen3-14B` given $(e_f, \text{window summary})$. Report **Balanced Accuracy** and **AUROC**.
  - Explicitly report `B0_Shuffled` and `B1_ExplainFree_Rule` on the exact same windows, AND run a small **Shortcut Vulnerability Audit** comparing our random-offset windows against naive peak-centered windows!
- **Axis 3 (Nearest-Neighbor Discrimination & Descriptive Collision)**:
  - Pair each test feature $f$ with its closest active neighbor $g = \arg\max_{g \neq f} \cos(w_{\text{dec}, f}, w_{\text{dec}, g})$. Present an activating example from $f$ and one from $g$ (in both orders A/B and B/A to cancel position bias!) and measure **Discrimination Accuracy** via `Qwen3-14B` exact `A`/`B` logprobs.
  - Measure **Descriptive Collision Rate** (fraction of features whose explanation has cosine similarity $>0.85$ with another feature's explanation) and **Mean Pairwise Similarity** (lower = less collapse).
- **Axis 4 (Causal Steering Fidelity)**:
  - Extract predicted causal effect polarity/concept from $e_f$ using `Qwen3-14B` and compute agreement with the empirically measured Chronos-T5 forecast shift $\Delta\hat{y}$ (exact directional match / correlation across 6 forecast shift dimensions) and ESM-2 amino-acid class logit shifts (top-3 physicochemical class overlap / Spearman correlation).

### Statistical Analysis Plan
- Report means with **95% bootstrap confidence intervals** ($B=2{,}000$ resamples over the 80 held-out test features).
- Perform **paired two-sided permutation tests / Wilcoxon signed-rank tests** across test features for key pairwise comparisons (D1_Struct_FewShot vs. B2_Raw; D2_Latent vs. B0_Shuffled and B3_kNN; D3_Hybrid vs. D1_Struct_FewShot), reporting exact $p$-values (Holm-Bonferroni corrected) and **paired Cohen's $d$** effect sizes.

---

## 5. Compute, Environment & Execution Timeline (DSI Slurm)

All training, activation extraction, LLM inference, and evaluation run strictly on **DSI Slurm GPU nodes** (`--account=general_group --partition=general --gres=gpu:1`), logging every job into `dsi-slurm-artifacts/<JOB_ID>/job.json`.
1. **Setup & Smoke Test (~10 min)**: Install `torch`, `transformers`, `peft`, `accelerate`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `sentence-transformers`, `chronos-forecasting`, `einops` into `.venv` via `uv add --project .`; run a quick 1-GPU Slurm smoke test verifying CUDA, `HF_HOME`, Chronos-T5, ESM-2, and Qwen loading.
2. **Stage A — Non-LLM SAE Pipelines (~15 min, parallel Slurm jobs)**:
   - Job A1: Generate TS corpus + extract Chronos-T5-small activations + train TopK SAEs (Block 3 & 5) + profile features + run causal forecast steering.
   - Job A2: Load ESM-2-8M + public InterPLM Layer 4 SAE + profile 6,000 SwissProtCLAP proteins + run causal logit steering.
3. **Stage B — Verbalizers D1, D2, D3 (~25 min, parallel Slurm jobs)**:
   - Job B1: Run D1 (`B2_Raw`, `D1_Struct_ZeroShot`, `D1_Struct_FewShot_ICL`) & D3 (`D3_Steering_Only`, `D3_Hybrid_Steering_ICL`) & `B3_kNN` on Time Series & Proteins with `Qwen2.5-7B-Instruct`.
   - Job B2: Train & evaluate `D2_Latent_DecoderOnly` and `D2_Latent_DecoderPlusAct` (+ Joint Injection & Sign Reversal interventions) on Time Series with `Qwen2.5-7B-Instruct`.
   - Job B3: Train & evaluate `D2_Latent_DecoderOnly` and `D2_Latent_DecoderPlusAct` on Proteins with `Qwen2.5-7B-Instruct`.
4. **Stage C — 4-Axis Shortcut-Proof Evaluation (~15 min, Slurm GPU job)**:
   - Job C1: Run `Qwen3-14B` + `all-MiniLM-L6-v2` 4-axis evaluation + shortcut audit across all verbalizers & controls for both domains.
5. **Stage D — Analysis, Plots & Final Documentation (~20 min)**:
   - Statistical tests, error analysis, publication-quality figures (`figures/`), `REPORT.md`, and `README.md`.

---

## 6. Potential Challenges & Mitigations
- **`chronos-forecasting` dependency conflicts**: Chronos-T5 is a standard HuggingFace T5 (`AutoModelForSeq2SeqLM.from_pretrained("amazon/chronos-t5-small")`) with simple uniform-bin mean-scaling tokenization! If `chronos-forecasting` has version conflicts with latest `transformers`, we can either install compatible versions OR implement the exact 30-line `MeanScaleUniformBins` tokenizer directly on top of `transformers.T5ForConditionalGeneration` (giving us even cleaner direct hook access to encoder hidden states and `generate()`!). We will test `chronos-forecasting` first and verify exact equivalence.
- **Training data supervision for D2 (Cross-Modal Latent Verbalizer)**: To avoid circularity, D2 is trained strictly on **train-split features** (disjoint from the 80 test features), and we report performance on (a) all held-out test features, (b) features whose closest training decoder cosine similarity is $<0.5$ (hard generalization subset), and (c) compositional & sign-reversal interventions.
- **Slurm preemption on `general` partition**: Keep each job modular and short (10–30 min), save checkpoints/artifacts to workspace immediately, and log every job cleanly in `dsi-slurm-artifacts/<JOB_ID>/`.
