# Verbalizers for Sparse Autoencoders in Non-LLM Models: Cross-Paradigm Feasibility, Read–Write Dissociation, and Shortcut-Proof Evaluation

## 1. Executive Summary

Sparse Autoencoders (SAEs) increasingly decompose superposed activations in non-language scientific models—including time-series foundation models and protein language models—into putatively monosemantic features. Yet unlike Large Language Models (LLMs), non-LLM domains lack native language inputs and share no token-level alignment with any verbalizer LLM, leaving the vast majority of learned features unlabeled (e.g., 82.8% labeled `unknown` in *Dissecting Chronos*, Mishra 2026). This study presents the first systematic feasibility investigation, cross-paradigm benchmark, and shortcut-proof evaluation framework for **verbalizing SAE features in non-LLM models without native language data**, spanning two complementary modalities: a **newly fitted TopK SAE** on a continuous numerical time-series foundation model (`amazon/chronos-t5-small`, Layer 5, $d_{\text{SAE}} = 4{,}096, k = 32$) and a **public pretrained SAE** on a discrete biological sequence model (`facebook/esm2_t6_8M_UR50D` + `Elana/InterPLM-esm2-8m`, Layer 4, $d_{\text{SAE}} = 10{,}240$).

Across 80 strictly held-out test features per domain evaluated by an independent larger judge (`Qwen/Qwen3-14B` via exact next-token logprobs) on a **4-axis shortcut-proof protocol** (Ground-Truth Alignment, Random-Offset Natural-Window Detection, Nearest-Neighbor Discrimination & Collision, and Causal Steering Fidelity), four central findings emerge:
1. **Structured Descriptors Bridge the Modality Gap, While Few-Shot ICL Exhibits a Domain-Specific Hallucination Dichotomy**: Converting raw numerical waveforms to structured statistical/spectral descriptors plus contrastive 5-shot ICL (`D1_Struct_FewShot_ICL`) achieves the highest time-series behavioral fidelity (`0.762` random-offset detection balanced accuracy / `0.833` AUROC vs. `0.509` / `0.512` for raw zero-shot; paired Cohen's $d = +1.10$, Holm $p < 0.0001$). Conversely, on proteins—where few-shot targets reference curated Swiss-Prot enzyme families not uniquely inferable from 31-aa sequence statistics—few-shot ICL triggers severe *style-induced functional hallucination*, dropping GT semantic agreement from `0.517` (`D1_Struct_ZeroShot`) to `0.324` ($d = -1.18$, Holm $p < 0.0001$) and neighbor discrimination from `0.637` to `0.487`.
2. **Cross-Modal Representation-Space Verbalization (D2) Is Feasible Without Token Alignment—and 12× Faster—When Pairing Decoder Vectors With Mean Activating States (`w_dec + h̄`)**: Projecting non-LLM SAE vectors via a 2-layer MLP into `Qwen2.5-7B-Instruct` at Layer 1 (`?` norm-matched injection + downstream LoRA) with **zero example retrieval at inference** beats shuffled controls substantially on Chronos-T5 (`GT Judge = 0.554` vs. `0.361`, highest single-concept accuracy `0.562`, `10.1s` vs. `121.0s` for ICL). On proteins, concatenating the activation-weighted mean state $\bar{h}_f$ with $w_{\text{dec}, f}$ produces a massive gain (`GT Judge`: `0.303 → 0.472`, $d = +0.56$, Holm $p < 0.0001$) and outperforms closed-set $k$-NN decoder retrieval on hard out-of-distribution features (`max_train_cos < 0.273`: `0.465` vs. `0.336`). However, algebraic probes reveal limited compositional addition (`56.7%` mention either concept, `6.7%` both) and near-zero linear sign-reversal equivariance (`8.7%` flip to opposite), reflecting the non-negative cone geometry of ReLU/TopK SAEs.
3. **Discovery and Resolution of the Non-LLM "Read–Write Dissociation"**: Causal steering verbalizers (`D3_Steering_Only`) achieve vastly superior causal fidelity (`0.770` Chronos, `0.826` Proteins, Holm $p < 0.0001$) over input-only verbalizers (`0.406–0.545`), yet standard 1-sentence hybrids still fail causally (`0.435` Chronos) because **37.1% (13/35)** of directional Chronos-T5 features steer forecasts in the *opposite* direction of their activating input (acting as mean-reversion/saturation brakes). A targeted follow-up ablation separating output into explicit `"Input trigger: ... Causal forecast effect: ..."` sentences (`D3_Dual_ReadWrite`) resolves the trade-off, nearly doubling causal fidelity (`0.435 → 0.840`, `98.5%` directional accuracy) while achieving the **highest nearest-neighbor discrimination (`0.775`)** and preserving top-tier GT alignment (`0.582`).
4. **Shortcut & Collision Audits Expose Severe Pitfalls in Standard Auto-Interp Metrics**: Naive peak-centered + highlighted windows allow an explanation-free logistic rule to score `0.938` (Chronos) and `1.000` (Proteins) balanced accuracy—and peak-centering alone without highlighting still leaks `0.873` (`AUROC = 0.943`) on proteins. Our random-offset protocol drives explanation-free and shuffled controls to chance (`0.479–0.562`) while preserving sharp separation across verbalizers. Moreover, embedding-cosine GT similarity is systematically gamed by template copying (scoring hallucinated protein ICL at `0.597` vs. faithful zero-shot at `0.372`), demonstrating that **multi-axis evaluation combining random-offset detection, position-debiased neighbor discrimination, and causal steering verification is essential for non-LLM SAE verbalizers**.

---

## 2. Research Question, Motivation & Hypotheses

### 2.1 Research Question
> *How effectively can natural-language verbalizers—spanning structured zero-shot/few-shot in-context learning (D1), cross-modal representation-space fine-tuning (D2), and causal steering-informed prompting (D3)—explain SAE features in non-LLM models without native language data, and how should such verbalizers be evaluated without structural shortcuts or descriptive collision?*

### 2.2 Motivation & Literature Gap
While automated SAE feature interpretation for LLMs has progressed from behavioral summarization (*Delphi*, Paulo et al., 2025) to direct representation-space verbalization (*LatentQA*, Pan et al., 2026; *Activation Oracles*, Karvonen et al., 2026; *SAEVerbalizer*, Meng et al., 2026), transferring these paradigms to non-LLM scientific models faces two structural obstacles:
1. **The Behavioral Modality Gap**: Activating contexts are continuous numerical waveforms (`[0.12, -0.45, ...]`) or amino-acid strings (`MVRLF...`), not natural prose.
2. **The Representation-Space Gap**: Non-LLM SAE decoder directions $w_{\text{dec}, i} \in \mathbb{R}^{d_{\text{non-LLM}}}$ live in an alien latent space with zero vocabulary or token-level alignment to any verbalizer LLM, precluding *SAEVerbalizer*'s token-aligned affine adapter. Meanwhile, *DAO* (Yamamoto et al., 2026) demonstrated cross-modal projection for diffusion models (which have rich natural image–caption pairs), leaving non-visual scientific SAEs unexplored.
3. **Evaluation Fragility**: Recent audits demonstrate that standard *Delphi* auto-interp benchmarks suffer from **descriptive collision** (82.1% shared labels; McCann, 2026) and **structural evaluation shortcuts** (0.97+ balanced accuracy without reading explanations; Chen, 2026).

### 2.3 Direction Budget (Phase 1 Pruning)
Following our pre-registered direction budget (`literature_review.md`, `planning.md`), six candidate directions were scored out of 20 across literature evidence, hypothesis fit, information gain, and feasibility; the top three were retained:
- **KEEP D1 (19.0/20)** — *In-Context / Few-Shot Structured Behavioral Verbalizers* (raw inputs vs. structured statistical/spectral/physicochemical descriptors vs. contrastive few-shot ICL).
- **KEEP D2 (19.0/20)** — *Cross-Modal Representation-Space Fine-Tuned SAE Verbalizer* (2-layer MLP projector + Layer-1 norm-matched `?` placeholder injection + downstream LoRA on `Qwen2.5-7B-Instruct`, tested on held-out features and algebraic interventions $w_a + w_b$, $-w_a$).
- **KEEP D3 (19.0/20)** — *Causal / Steering-Informed Verbalizers + 4-Axis Shortcut-Proof Evaluation* (Chronos forecast $\Delta\hat{y}$ and ESM-2 amino-acid logit steering, evaluated under Chen 2026 & McCann 2026 controls).
- **PRUNED**: D4 *Evo-2 7B/40B + Goodfire SAE* (14.5/20; specialized FP8/StripedHyena2 infrastructure risk), D5 *AVPO input-text DPO inverter* (13.5/20; non-LLM floats/amino-acid strings lack native source text to invert), D6 *End-to-end unsupervised NLA retraining base model* (11.5/20; alters the target non-LLM rather than explaining its SAEs).

### 2.4 Testable Sub-Hypotheses
- **H1 (Modality Gap & Structured ICL)**: Raw non-LLM inputs (`B2_Raw_ZeroShot`) yield poor alignment and detection, while structured domain descriptors + contrastive few-shot ICL (`D1_Struct_FewShot_ICL`) significantly improve all 4 axes ($p < 0.01$).
- **H2 (Cross-Modal Latent Verbalization Feasibility)**: A lightweight cross-modal projector + downstream LoRA verbalizer (`D2_Latent`) trained on disjoint train-split features generalizes significantly above shuffled controls (`B0_Shuffled`), rivals closed-set $k$-NN decoder retrieval (`B3_kNN_Decoder`) with zero inference-time retrieval, and responds coherently to joint addition ($w_a + w_b$) and sign reversal ($-w_a$).
- **H3 (Causal Steering Complementarity)**: Incorporating quantitative causal steering effects (`D3_Steering_Only`, `D3_Hybrid_Steering_ICL`) yields the highest Causal Steering Fidelity and Neighbor Discrimination, especially on real-world/ambiguous features.
- **H4 (Evaluation Integrity)**: Naive peak-centered/highlighted detection windows admit high explanation-free shortcut accuracy ($>0.80$), whereas random-offset natural windows drive explanation-free and shuffled controls to chance ($\approx 0.50$) while preserving strong separation among verbalizer paradigms.

---

## 3. Experimental Setup & Methodology

### 3.1 Non-LLM Models, Datasets & SAE Pipelines (Stage A)

#### Domain 1: Time Series (`amazon/chronos-t5-small` + Fitted TopK SAE)
- **Backbone**: `amazon/chronos-t5-small` (46M parameters, $d_{\text{model}} = 512$, 6 encoder blocks, 4,096 uniform quantization bins via exact `ChronosMeanScaleTokenizer` implemented in [src/chronos_utils.py](src/chronos_utils.py)).
- **Corpus ([src/ts_data.py](src/ts_data.py))**: 9,878 univariate series ($L=128$, strict train/eval split: 7,898 train / 1,980 eval, seed=42) combining:
  - *Synthetic Diagnostic Suite* (6,000 series): 12 canonical generative temporal concepts (`upward_linear_trend`, `downward_linear_trend`, `low_freq_seasonality`, `high_freq_oscillation`, `upward_level_shift`, `downward_level_shift`, `positive_spike_anomaly`, `negative_dip_anomaly`, `high_volatility_burst`, `damped_oscillation`, `accelerating_growth`, `white_noise_stationary`; 400 each) + 6 pairwise composite concept classes (200 each = 1,200).
  - *Real-World ETT Windows* (3,878 sliding windows): sampled with strict temporal train/eval separation from `datasets/ett/{ETTh1,ETTh2,ETTm1}.csv` across all 7 physical channels.
  - *External OOD Benchmark*: 492 single-series items from `datasets/timeseries_exam/` (`AutonLab/TimeSeriesExam1`) for zero-shot OOD concept-keyword consistency.
- **TopK SAE Fitting ([src/stage_a_chronos.py](src/stage_a_chronos.py))**: Trained TopK SAEs ($d_{\text{SAE}} = 4{,}096 = 8\times d_{\text{model}}$, $k = 32$, unit-norm decoder columns, Adam `lr=3e-4`, 8 epochs over 1,010,944 training tokens, dead-feature auxiliary loss `k_aux=128`, `aux_coeff=1/32`) on **Encoder Layer 3 (mid)** and **Encoder Layer 5 (final, primary)**.
- **Feature Split**: From 2,235 active candidate features (Layer 5), we partitioned **480 train features** and **80 strictly disjoint held-out test features** (0 overlap): 48 single-concept (`single`), 16 composite (`composite`), and 16 unlabeled real-world ETT-dominant (`real_ett`) features. Median nearest training decoder cosine similarity on test features is `0.314`.
- **Causal Forecast Steering**: For every profiled feature, we inject $+\alpha w_{\text{dec}, f}$ ($\alpha = 1.5\times$ mean residual norm) at Encoder Layer 5 across 8 diverse neutral/flat and real ETT contexts ($L=128$) and decode Chronos-T5 greedy median forecasts ($H=32$), measuring deterministic shifts $\Delta\text{level}$, $\Delta\text{slope}$, $\Delta\text{std}$, $\Delta\text{low\_fft}$, $\Delta\text{high\_fft}$, $\Delta\text{max\_spike}$, $\Delta\text{min\_dip}$, and cross-context consistency (mean `+0.421`).

#### Domain 2: Proteins (`facebook/esm2_t6_8M_UR50D` + Public InterPLM Layer 4 SAE)
- **Backbone & Public SAE**: `facebook/esm2_t6_8M_UR50D` ($d_{\text{model}} = 320$, 6 layers) paired with the public pretrained checkpoint `datasets/interplm_esm2_8m_sae/layer_4/ae_normalized.pt` ($d_{\text{SAE}} = 10{,}240$, $32\times$ expansion; loaded via [src/protein_utils.py](src/protein_utils.py)).
- **Corpus ([src/stage_a_protein.py](src/stage_a_protein.py))**: 5,000 length-filtered (64–320 aa), description-deduplicated reviewed proteins sampled from `datasets/swissprot_clap/` (`vinesmsuic/SwissProtCLAP`, 541,159 proteins), split into 3,800 activation-profiling / 1,200 held-out detection-eval proteins.
- **Zero-Leakage Discipline**: Behavioral prompts (`B2`, `D1`, `D3`) receive **only** amino-acid substrings, sequence position (`N-terminal`/`internal`/`C-terminal`), Kyte-Doolittle hydropathy, charge balance, cysteine/proline/glycine fractions, shared 3-mer motifs, and causal ESM-2 logit steering shifts—**never Swiss-Prot text**. Ground-truth reference summaries (`gt_description`) are aggregated strictly from Swiss-Prot functional descriptions of top-activating proteins and held out for evaluation (and for D1 few-shot / D2 training targets on the disjoint train split).
- **Feature Split**: From 2,121 active candidate features, 560 features with coherent Swiss-Prot consensus were split into **480 train** and **80 held-out test** features (matched mean lexical coherence `0.511` in both splits; median `max_train_cos = 0.273`).
- **Causal Logit Steering**: Injecting $+\alpha w_{\text{dec}, f}$ at ESM-2 Layer 4 across 8 diverse protein contexts produces strong amino-acid output logit shifts (mean $|\Delta\text{logit}| = 1.035$), summarized across 7 biochemical classes (`hydrophobic`, `positively_charged`, `negatively_charged`, `polar_uncharged`, `aromatic`, `cysteine`, `proline_glycine`).

### 3.2 Verbalizer Methods Compared (Stage B)
All generative verbalizers share a single open-weight backbone—**`Qwen/Qwen2.5-7B-Instruct`** (`bf16`, greedy decoding `do_sample=False`, `max_new_tokens=90`, non-truncation assertion `seq_len < 12000`)—producing concise 1–2 sentence feature explanations on the identical 80 test features per domain:

| ID | Paradigm | Input at Inference | Requires Retrieval? | Implementation |
|---|---|---|---|---|
| `B0_Shuffled` | Control | Random derangement of `D3_Hybrid` explanations | N/A | [src/stage_b_prompt_verbalizers.py](src/stage_b_prompt_verbalizers.py) |
| `B1_ExplainFree_Rule` | Shortcut Audit | 5-fold CV logistic regression on window metadata only (no text) | N/A | [src/stage_c_evaluate.py](src/stage_c_evaluate.py) |
| `B2_Raw_ZeroShot` | Baseline (D1a) | Top-5 activating raw 32-pt series / raw 31-aa substrings | Yes | [src/stage_b_prompt_verbalizers.py](src/stage_b_prompt_verbalizers.py) |
| `B3_kNN_Decoder` | Latent Baseline | Cosine nearest neighbor in train $w_{\text{dec}}$ returning train GT text | No (dict lookup) | [src/stage_b_prompt_verbalizers.py](src/stage_b_prompt_verbalizers.py) |
| `D1_Struct_ZeroShot` | Behavioral (D1b) | Structured statistical/spectral or physicochemical/motif profile (top-5) | Yes | [src/stage_b_prompt_verbalizers.py](src/stage_b_prompt_verbalizers.py) |
| `D1_Struct_FewShot_ICL` | Behavioral (D1c) | Structured top-5 + 3 contrastive negatives + 4–5 train ICL exemplars | Yes | [src/stage_b_prompt_verbalizers.py](src/stage_b_prompt_verbalizers.py) |
| `D2_Latent_DecoderOnly` | Cross-Modal Latent (D2a) | Unit decoder vector $w_{\text{dec}, f}$ only $\to$ 2-layer MLP ($1024$ hidden, GELU, LN) $\to$ $K=4$ norm-matched `?` tokens at Layer 1 + downstream LoRA ($l \in [2,27]$, $r=16, \alpha=32$, 10 epochs, hypersphere noise $\sigma=0.04$) | **No (zero retrieval)** | [src/stage_b_latent_verbalizer.py](src/stage_b_latent_verbalizer.py) |
| `D2_Latent_DecoderPlusAct` | Cross-Modal Latent (D2b) | Concatenated $[w_{\text{dec}, f}, \bar{h}_f]$ (decoder + activation-weighted mean residual state) $\to$ same MLP + Layer-1 injection + downstream LoRA | **No (zero retrieval)** | [src/stage_b_latent_verbalizer.py](src/stage_b_latent_verbalizer.py) |
| `D3_Steering_Only` | Causal (D3a) | Quantitative causal steering signature alone + 3 format exemplars | No (steering only) | [src/stage_b_prompt_verbalizers.py](src/stage_b_prompt_verbalizers.py) |
| `D3_Hybrid_Steering_ICL` | Hybrid (D3b) | Structured top-5 + 3 contrastive negatives + causal steering signature + ICL exemplars | Yes + steering | [src/stage_b_prompt_verbalizers.py](src/stage_b_prompt_verbalizers.py) |
| `D3_Dual_ReadWrite` *(Ablation)* | Dual Hybrid (D3c) | Same evidence as `D3_Hybrid`, explicitly prompting 2 sentences: `"Input trigger: ... Causal forecast effect: ..."` (`max_new_tokens=110`, Chronos-T5) | Yes + steering | [src/exp_readwrite_ablation.py](src/exp_readwrite_ablation.py) |

### 3.3 4-Axis Shortcut-Proof & Collision-Aware Evaluation Protocol (Stage C)
All explanations are evaluated strictly offline on DSI Slurm GPU nodes by an independent, larger, distinct-generation judge—**`Qwen/Qwen3-14B`** (`bf16`, `enable_thinking=False`) using exact first-token choice logprobs—paired with **`sentence-transformers/all-MiniLM-L6-v2`** ([src/stage_c_evaluate.py](src/stage_c_evaluate.py)):
- **Axis 1 (Ground-Truth Alignment)**: (a) Dense embedding cosine similarity `GT_Cos` to reference GT description; (b) `Qwen3-14B` expected 1–5 semantic agreement normalized to $[0,1]$ (`GT_Judge`); (c) Chronos single-concept exact match (`SC_Acc`, $n=48$) and external OOD `TimeSeriesExam1` category-keyword consistency ($n=54$).
- **Axis 2 (Shortcut-Proof Random-Offset Detection)**: For each test feature, 4 held-out windows (2 active, 2 inactive; 320 windows/domain) are cropped with **uniform random offsets** (never centered on peak activation, zero activation highlighting). `Qwen3-14B` computes $P(\text{YES} \mid e_f, \text{window})$, reporting Balanced Accuracy (`Det_BA`) and `Det_AUROC`. Audited directly against `B0_Shuffled` and `B1_ExplainFree_Rule` on both random-offset and naive peak-centered windows (*Chen, 2026*).
- **Axis 3 (Nearest-Neighbor Discrimination & Collision)**: Each test feature $f$ is paired with its closest active neighbor $g = \arg\max_{g\neq f} \cos(w_{\text{dec},f}, w_{\text{dec},g})$. `Qwen3-14B` judges which held-out activating example matches $e_f$ in **both orders (A/B and B/A)** to eliminate position bias, yielding `Disc_Acc` and `Disc_Prob`, alongside `Coll@0.85`, `Coll@0.90`, `Mean Max Peer Sim`, and `Unique Exact Ratio` (*McCann, 2026*).
- **Axis 4 (Causal Steering Fidelity)**: `Qwen3-14B` extracts implied directional shift (`U`/`D`/`N`) on Chronos-T5 and implied 7-class amino-acid enrichment on ESM-2, scored against empirically measured Chronos forecast shifts ($\Delta\text{level} + 0.5\Delta\text{slope}$) and ESM-2 Layer-4 causal class logit shifts.
- **Statistical Testing ([src/stage_d_analyze_and_plot.py](src/stage_d_analyze_and_plot.py))**: 95% bootstrap CIs ($B=2{,}000$ resamples over $n=80$ test features), two-sided paired permutation tests ($5{,}000$ permutations) with Holm–Bonferroni correction across 8 pre-specified hypothesis contrasts per metric, plus paired Cohen's $d$.

### 3.4 Compute, Reproducibility & Slurm Job Ledger
All workloads ran exclusively on the University of Chicago DSI Slurm cluster (`--account=general_group --partition=general`, isolated `.venv` with Python 3.12, PyTorch `>=2.14.1`, Transformers `>=5.20.2`, PEFT `>=0.21.3`, SciPy `>=1.15.3`, scikit-learn `>=1.7.2`, local offline `HF_HOME`, seed `42`). Zero external LLM API spend was incurred ($0.00); all experiments are 100% locally reproducible.

| Job ID | Script | Purpose | Hardware (Node) | Elapsed | Status |
|---|---|---|---|---|---|
| `2357572` | `scripts/stage_a_protein.sbatch` | Stage A2: ESM-2 + InterPLM L4 SAE profiling & logit steering | NVIDIA A100 80GB (`j005-ds`) | `00:00:39` | `COMPLETED` |
| `2357583` | `scripts/stage_a_chronos.sbatch` | Stage A1: Chronos-T5 TopK SAE (L3/L5) eval, profiling & forecast steering | NVIDIA A40 46GB (`g009`) | `00:01:17` | `COMPLETED` |
| `2357578` | `scripts/stage_b_latent_protein.sbatch` | Stage B2-Protein: D2 Latent (`w_dec` & `w_dec+h̄`) training + inference | NVIDIA A40 46GB (`g009`) | `00:13:30` | `COMPLETED` |
| `2357584` | `scripts/stage_b_prompt_chronos.sbatch` | Stage B1-Chronos: B0, B2, B3, D1 (0/few-shot), D3 (steer/hybrid) | NVIDIA A40 46GB (`g009`) | `00:08:27` | `COMPLETED` |
| `2357585` | `scripts/stage_b_prompt_protein.sbatch` | Stage B1-Protein: B0, B2, B3, D1 (0/few-shot), D3 (steer/hybrid) | NVIDIA A40 46GB (`g009`) | `00:08:28` | `COMPLETED` |
| `2357586` | `scripts/stage_b_latent_chronos.sbatch` | Stage B2-Chronos: D2 Latent + Joint Addition & Sign-Reversal suite | NVIDIA A40 46GB (`g009`) | `00:08:28` | `COMPLETED` |
| `2357591` | `scripts/stage_c_eval_chronos.sbatch` | Stage C1-Chronos: 4-axis shortcut-proof eval (`Qwen3-14B` + MiniLM) | NVIDIA A100 80GB (`j005-ds`) | `00:08:07` | `COMPLETED` |
| `2357602` | `scripts/stage_c_eval_protein.sbatch` | Stage C2-Protein: 4-axis shortcut-proof eval (`Qwen3-14B` + MiniLM) | NVIDIA A40 46GB (`g009`) | `00:17:17` | `COMPLETED` |
| `2357608` | `scripts/exp_readwrite.sbatch` | Follow-Up Ablation: Chronos `D3_Dual_ReadWrite` generation + 4-axis eval | NVIDIA A40 46GB (`g009`) | `00:13:50` | `COMPLETED` |
| `2358482` | `scripts/stage_d.sbatch` | Stage D: Bootstrap CIs, permutation tests, and 6 publication figures | CPU node (`g009`) | `00:00:45` | `COMPLETED` |

*(Earlier debugging/cancelled jobs `2357554`, `2357570`, `2357571`, `2357573`, `2357574`, `2357582`, `2357595`, `2357604`, plus initial Stage D run `2358481`, are all archived with complete `job.json` records under `dsi-slurm-artifacts/`.)*

---

## 4. Results

### 4.1 Stage A: Non-LLM SAE Reconstruction & Causal Relevance

| Domain / Model | Layer | $d_{\text{model}} \to d_{\text{SAE}}$ | Sparsity | Eval $R^2$ | Dead Frac | Clean NMSE | SAE Recon NMSE | Zero-Ablate NMSE | Forecast Recovery | Active / Split |
|---|---|---|---|---|---|---|---|---|---|---|
| **Chronos-T5-Small** (Fitted TopK) | Enc L3 | $512 \to 4{,}096$ | $L_0 = 32.0$ | `0.9200` | `0.0%` | `0.241` | `0.227` | `11.084` | `1.0000` | — |
| **Chronos-T5-Small** *(Primary)* | Enc L5 | $512 \to 4{,}096$ | $L_0 = 32.0$ | `0.8934` | `0.0%` | `0.241` | `0.243` | `3.927` | `0.9992` | `2,235` (480 tr / 80 te) |
| **ESM-2-8M** (Public InterPLM) | Block L4 | $320 \to 10{,}240$ | ReLU (public) | *pretrained* | *public* | — | — | — | Mean $|\Delta\text{logit}| = 1.035$ | `2,121` (480 tr / 80 te) |

Both non-LLM SAEs are cleanly validated prior to verbalization: Chronos-T5 Layer 5 preserves `99.92%` of clean forecasting accuracy (`sae_recon_nmse = 0.243` vs. `zero_ablate_nmse = 3.927`) with `0.0%` dead features, while InterPLM Layer 4 yields 2,121 active features with matched Swiss-Prot coherence (`0.511`) and strong causal logit steering (`|\Delta\text{logit}| = 1.035`).

---

### 4.2 Main 4-Axis Benchmark Across Both Non-LLM Domains

![Figure 1: 4-Axis Shortcut-Proof Evaluation Comparison](figures/fig1_main_4axis_comparison.png)

#### Table 1: Time Series — `amazon/chronos-t5-small` (Layer 5 TopK SAE, $n = 80$ Held-Out Features; Mean with 95% Bootstrap CI)

| Method | GT Cos (MiniLM) | GT Judge (Qwen3-14B) | Single-Concept Acc ($n=48$) | Det BalAcc (Rand-Offset) | Det AUROC | NN Disc Acc | Coll@0.90 / Uniq | Causal Fidelity | Infer Time (80 feats) |
|---|---|---|---|---|---|---|---|---|---|
| `B0_Shuffled` *(Ctrl)* | 0.564 [0.53, 0.59] | 0.361 [0.31, 0.41] | 0.188 | 0.544 | 0.520 | 0.550 | 0.96 / 1.00 | 0.463 [0.37, 0.55] | 0.0s |
| `B2_Raw_ZeroShot` | 0.437 [0.42, 0.45] | 0.466 [0.45, 0.49] | 0.333 | 0.509 | 0.512 | 0.600 | 0.93 / 1.00 | 0.595 [0.53, 0.66] | 22.0s |
| `B3_kNN_Decoder` | 0.724 [0.67, 0.78] | 0.524 [0.45, 0.60] | 0.479 | 0.666 | 0.679 | 0.500 | 0.95 / 0.75 | 0.462 [0.38, 0.54] | 0.01s |
| `D1_Struct_ZeroShot` | 0.453 [0.44, 0.47] | 0.511 [0.48, 0.54] | 0.417 | 0.647 | 0.723 | 0.675 | 1.00 / 1.00 | 0.406 [0.30, 0.51] | 34.4s |
| `D1_Struct_FewShot_ICL` | 0.598 [0.56, 0.64] | **0.585** [0.54, 0.63] | 0.396 | **0.762** | **0.833** | <u>0.750</u> | 0.93 / 1.00 | 0.466 [0.38, 0.55] | 121.0s |
| `D2_Latent_DecoderOnly` | <u>0.733</u> [0.68, 0.79] | 0.528 [0.46, 0.60] | 0.458 | 0.616 | 0.651 | 0.637 | 1.00 / 0.43 | 0.531 [0.44, 0.61] | **10.0s** *(136s tr)* |
| `D2_Latent_DecoderPlusAct` | **0.796** [0.75, 0.85] | 0.554 [0.48, 0.63] | **0.562** | 0.641 | 0.652 | 0.575 | 0.99 / 0.50 | 0.504 [0.41, 0.59] | <u>10.1s</u> *(133s tr)* |
| `D3_Steering_Only` | 0.560 [0.53, 0.59] | 0.319 [0.28, 0.36] | 0.208 | 0.469 | 0.495 | 0.500 | **0.78** / 0.88 | <u>0.770</u> [0.70, 0.84] | 14.7s |
| `D3_Hybrid_Steering_ICL` | 0.613 [0.58, 0.65] | 0.580 [0.54, 0.62] | 0.396 | <u>0.738</u> | <u>0.824</u> | 0.713 | 0.96 / 1.00 | 0.435 [0.35, 0.52] | 129.7s |
| `D3_Dual_ReadWrite` *(Abl.)* | 0.406 | <u>0.582</u> | — | 0.644 | 0.733 | **0.775** | — | **0.840** *(98.5% dir)* | 311.8s *(bs=4)* |

*(Bold = best; underlined = second-best. Full per-feature records in [results/chronos/evaluation_results.json](results/chronos/evaluation_results.json) and [results/chronos/ablation_dual_readwrite.json](results/chronos/ablation_dual_readwrite.json).)*

#### Table 2: Proteins — `facebook/esm2_t6_8M_UR50D` + Public InterPLM SAE (Layer 4, $n = 80$ Held-Out Features; Mean with 95% Bootstrap CI)

| Method | GT Cos (MiniLM) | GT Judge (Qwen3-14B) | Det BalAcc (Rand-Offset) | Det AUROC | NN Disc Acc | Coll@0.90 / Uniq | Causal Fidelity | Infer Time (80 feats) |
|---|---|---|---|---|---|---|---|---|
| `B0_Shuffled` *(Ctrl)* | 0.615 [0.60, 0.63] | 0.367 [0.34, 0.39] | 0.479 | 0.500 | 0.512 | 1.00 / 1.00 | 0.552 [0.51, 0.59] | 0.0s |
| `B2_Raw_ZeroShot` | 0.359 [0.35, 0.37] | 0.498 [0.49, 0.50] | 0.586 | 0.596 | 0.487 | 0.69 / 1.00 | 0.490 [0.44, 0.54] | 32.6s |
| `B3_kNN_Decoder` | **0.705** [0.66, 0.76] | <u>0.508</u> [0.43, 0.58] | 0.542 | 0.539 | 0.475 | <u>0.66</u> / 0.81 | 0.533 [0.49, 0.57] | 0.01s |
| `D1_Struct_ZeroShot` | 0.372 [0.36, 0.38] | **0.517** [0.51, 0.53] | <u>0.588</u> | **0.667** | **0.637** | **0.56** / 1.00 | 0.500 [0.46, 0.53] | 43.0s |
| `D1_Struct_FewShot_ICL` | 0.597 [0.58, 0.61] | 0.324 [0.29, 0.36] | 0.579 | 0.594 | 0.487 | 0.99 / 1.00 | 0.545 [0.50, 0.59] | 165.8s |
| `D2_Latent_DecoderOnly` | 0.567 [0.54, 0.60] | 0.303 [0.25, 0.36] | 0.518 | 0.519 | 0.550 | 0.98 / 0.43 | 0.463 [0.43, 0.50] | <u>20.5s</u> *(378s tr)* |
| `D2_Latent_DecoderPlusAct` | <u>0.682</u> [0.64, 0.73] | 0.472 [0.40, 0.54] | 0.521 | 0.531 | 0.463 | 0.85 / 0.61 | 0.514 [0.48, 0.55] | **19.8s** *(371s tr)* |
| `D3_Steering_Only` | 0.531 [0.50, 0.56] | 0.345 [0.31, 0.38] | 0.540 | 0.525 | 0.463 | 0.69 / 1.00 | **0.826** [0.80, 0.85] | 44.8s |
| `D3_Hybrid_Steering_ICL` | 0.611 [0.59, 0.63] | 0.402 [0.38, 0.42] | **0.610** | <u>0.655</u> | <u>0.562</u> | 1.00 / 1.00 | <u>0.577</u> [0.53, 0.62] | 175.2s |

*(Full per-feature records in [results/protein/evaluation_results.json](results/protein/evaluation_results.json) and aggregate scorecard below.)*

![Figure 5: Comprehensive Multi-Axis Scorecard Heatmap](figures/fig5_dual_domain_scorecard_heatmap.png)

---

### 4.3 Hypothesis-Driven Paired Statistical Tests

Table 3 summarizes key pre-registered paired permutation tests ($5{,}000$ permutations, Holm–Bonferroni corrected across 8 contrasts per metric) and paired Cohen's $d$ effect sizes (full results in [results/statistical_summary.json](results/statistical_summary.json)):

| Domain | Contrast | GT Judge ($\Delta$, $d$, $p_{\text{Holm}}$) | Det BalAcc ($\Delta$, $d$, $p_{\text{Holm}}$) | Disc Prob ($\Delta$, $d$, $p_{\text{Holm}}$) | Causal Fid ($\Delta$, $d$, $p_{\text{Holm}}$) |
|---|---|---|---|---|---|
| **Chronos-T5** | `D1_Struct_FewShot_ICL` vs `B2_Raw_ZeroShot` (H1) | **+0.119**, $d=+0.58$, $p<0.0001$ | **+0.253**, $d=+1.10$, $p<0.0001$ | **+0.156**, $d=+0.46$, $p=0.0032$ | $-0.129$, $d=-0.27$, $p=0.132$ |
| **Chronos-T5** | `D1_Struct_FewShot_ICL` vs `D1_Struct_ZeroShot` (H1) | **+0.074**, $d=+0.40$, $p=0.0050$ | **+0.116**, $d=+0.49$, $p<0.0001$ | $+0.115$, $d=+0.28$, $p=0.090$ | $+0.060$, $d=+0.15$, $p=1.000$ |
| **Chronos-T5** | `D2_Latent_DecoderOnly` vs `B0_Shuffled` (H2) | **+0.167**, $d=+0.42$, $p<0.0001$ | $+0.072$, $d=+0.20$, $p=0.383$ | $+0.040$, $d=+0.08$, $p=1.000$ | $+0.068$, $d=+0.11$, $p=1.000$ |
| **Chronos-T5** | `D3_Steering_Only` vs `B0_Shuffled` (H3) | $-0.041$, $d=-0.14$, $p=0.943$ | $-0.075$, $d=-0.21$, $p=0.370$ | $-0.043$, $d=-0.08$, $p=1.000$ | **+0.307**, $d=+0.65$, $p<0.0001$ |
| **Proteins** | `D1_Struct_FewShot_ICL` vs `D1_Struct_ZeroShot` (H1) | **-0.193**, $d=-1.18$, $p<0.0001$ | $-0.006$, $d=-0.02$, $p=1.000$ | $-0.121$, $d=-0.30$, $p=0.070$ | $+0.045$, $d=+0.25$, $p=0.092$ |
| **Proteins** | `D2_Latent_DecoderPlusAct` vs `D2_Latent_DecoderOnly` (H2) | **+0.169**, $d=+0.56$, $p<0.0001$ | $+0.003$, $d=+0.02$, $p=1.000$ | $-0.059$, $d=-0.20$, $p=0.434$ | $+0.050$, $d=+0.28$, $p=0.057$ |
| **Proteins** | `D3_Hybrid_Steering_ICL` vs `D1_Struct_FewShot_ICL` (H3) | **+0.078**, $d=+0.43$, $p<0.0001$ | $+0.034$, $d=+0.16$, $p=1.000$ | $+0.017$, $d=+0.08$, $p=1.000$ | $+0.032$, $d=+0.23$, $p=0.092$ |
| **Proteins** | `D3_Steering_Only` vs `B0_Shuffled` (H3) | $-0.022$, $d=-0.11$, $p=0.338$ | $+0.059$, $d=+0.21$, $p=0.637$ | $-0.085$, $d=-0.16$, $p=0.715$ | **+0.274**, $d=+1.37$, $p<0.0001$ |

---

### 4.4 Structural Shortcut Audit, Collision Audit & Feature Bucket Breakdown

![Figure 3: Structural Shortcut Audit (Chen, 2026) and Chronos Feature Bucket Breakdown](figures/fig3_shortcut_audit_and_buckets.png)

1. **Chen (2026) Structural Shortcut Audit (Figure 3A)**:
   - On naive peak-centered + highlighted evaluation windows, a simple 4-feature logistic regression *that never reads a single word of the explanation* achieves **`0.938` balanced accuracy on Chronos-T5** and **`1.000` on ESM-2 Proteins**.
   - Critically, even **removing activation highlighting** while keeping peak-centered crops still leaks **`0.873` balanced accuracy (`0.943` AUROC) on Proteins** (because peak positions in active segments concentrate at window centers, unlike inactive segments) and `0.578` (`0.639` AUROC) on Chronos-T5.
   - Our **random-offset natural-window protocol** collapses explanation-free accuracy to near-chance (`0.562` / `0.556` AUROC on Chronos; `0.517` / `0.545` AUROC on Proteins) and `B0_Shuffled` to chance (`0.544` / `0.520` AUROC on Chronos; `0.479` / `0.500` AUROC on Proteins), confirming H4.
2. **Chronos Feature Bucket Breakdown & External OOD Consistency (Figure 3B)**:
   - On **Synthetic Composite features** ($n=16$), `D2_Latent_DecoderOnly` achieves the highest GT Judge agreement (`0.753`, beating `D3_Hybrid` `0.735` and `D1_FewShot` `0.707`), while `D1_FewShot` and `D3_Hybrid` both hit **`0.875` detection accuracy**.
   - On **Real-World ETT features** ($n=16$, no synthetic labels), `D3_Hybrid_Steering_ICL` achieves the highest GT Judge (`0.623` vs. `0.606` `D1_FewShot`, `0.476` `D2_Dec`, `0.459` `B2_Raw`), while `D3_Steering_Only` reaches **`0.875` causal fidelity**.
   - On external OOD **`TimeSeriesExam1`** ($n=54$ features with matched OOD subcategory tags), `D1_Struct_ZeroShot` achieves the highest category-keyword consistency (`87.0%`, 47/54), followed by `B2_Raw_ZeroShot` (`74.1%`) and `D2_Latent_DecoderPlusAct` (`70.4%`), whereas templated ICL (`51.9%`) underperforms on OOD vocabulary diversity.
3. **McCann (2026) Specificity vs. Detection Trade-Off (Figure 2)**:
   - Nearly all concise LLM verbalizers hit `90–100%` `Coll@0.85` in MiniLM embedding space due to shared scientific framing phrases. At the stricter `Coll@0.90` threshold and under **position-debiased Nearest-Neighbor A/B Discrimination (`Disc_Acc`)**, clear separation emerges: `D1_Struct_ZeroShot` sits at the protein Pareto frontier (`Coll@0.90 = 0.56`, `Disc_Acc = 0.637`, `Det_AUROC = 0.667`), whereas hallucinating `D1_Struct_FewShot_ICL` collapses (`Coll@0.90 = 0.99`, `Disc_Acc = 0.487`). On Chronos-T5, `D1_Struct_FewShot_ICL` (`0.762` Det, `0.750` Disc) and `D3_Dual_ReadWrite` (`0.775` Disc) lead clearly over `B3_kNN_Decoder` (`0.500` Disc).

![Figure 2: Detection Fidelity vs. Nearest-Neighbor Specificity](figures/fig2_collision_vs_detection.png)

---

### 4.5 Direction 2 Cross-Modal Latent Generalization & Algebraic Interventions

![Figure 4: Direction 2 Latent Generalization (Hard vs. Near) and Algebraic Interventions](figures/fig4_latent_generalization_interventions.png)

1. **Hard vs. Near Out-of-Distribution Generalization (Figure 4A)**: Splitting the 80 held-out test features at median nearest-training decoder cosine similarity (`0.314` Chronos; `0.273` Proteins) exposes a striking divergence between closed-set retrieval (`B3_kNN_Decoder`) and learned cross-modal projection (`D2_Latent_DecoderPlusAct`):
   - On **Proteins**, `B3_kNN_Decoder` drops precipitously from `0.680` (near) to **`0.336` (hard)** ($\Delta = -0.344$), whereas **`D2_Latent_DecoderPlusAct` stays flat across the OOD boundary (`0.480` near vs. `0.465` hard)**—outperforming $k$-NN by **`+0.129`** on hard unseen features!
   - On **Chronos-T5**, both `D2_Latent_DecoderOnly` (`0.622` near vs `0.434` hard) and `D2_Latent_DecoderPlusAct` (`0.638` near vs `0.470` hard) beat `B3_kNN_Decoder` on near features (`0.570`) and match it on hard features (`0.478`), while running **12× faster** at inference (`10.0s` vs. `121.0s` for `D1_FewShot`) with **zero corpus scans**.
2. **Algebraic Interventions on Chronos-T5 `D2_Latent_DecoderOnly` (Figure 4B)**:
   - **Joint Compositional Addition** ($\text{norm}(w_a + w_b)$, 30 distinct concept pairs): `56.7%` of generated explanations correctly mention at least one constituent concept, and `6.7%` (2/30) jointly compose both concepts.
   - **Direction Sign Reversal** ($-w_a$, 23 directional features): Only `8.7%` (2/23) flip to the expected opposite concept (e.g., `-downward_linear_trend → upward linear trend + high freq oscillation`), while `0.0%` stay original—instead, 21/23 map onto neutral oscillatory/white-noise attractors (`damped oscillation`, `high-frequency oscillation`, `white noise`).

---

### 4.6 Mechanistic Discovery: Read–Write Dissociation & Dual Read–Write Ablation

![Figure 6: Chronos-T5 Read-vs-Write Dissociation and Dual Read-Write Ablation](figures/fig6_readwrite_dissociation_ablation.png)

Why did `D3_Hybrid_Steering_ICL` score only `0.435` on Chronos Causal Steering Fidelity despite receiving quantitative forecast-steering deltas in its prompt? Inspecting all directional Chronos-T5 test features ($n=35$ with $|\Delta\text{level} + 0.5\Delta\text{slope}| > 0.25\sigma$) reveals a fundamental mechanistic property of non-LLM forecasting SAEs (**Figure 6A**):
- **37.1% (13/35) of directional features are causally *opposite-signed* to their activating input** (e.g., Feature `2490` activates cleanly on `upward_linear_trend` with mean slope `+3.22σ`, yet $+\alpha$ steering pushes the Chronos forecast *downward* by $\Delta\text{level}=-1.32\sigma, \Delta\text{slope}=-0.46\sigma$, acting as a mean-reversion/saturation brake; Feature `416` shows $\Delta\text{level}=-17.33\sigma$).
- When asked for a standard 1-sentence explanation, the LLM verbalizes the input trigger ("Read") and drops the conflicting causal forecast effect ("Write").
- **Targeted Ablation (`D3_Dual_ReadWrite`, Job `2357608`, Figure 6B)**: Prompting the exact same `Qwen2.5-7B-Instruct` backbone with an explicit 2-sentence `"Input trigger: ... Causal forecast effect: ..."` schema resolves the dissociation completely: Causal Fidelity surges from **`0.435 → 0.840`** (**`98.5%` directional accuracy**, Pearson $r = +0.384$), Nearest-Neighbor Discrimination reaches the **overall Chronos benchmark high (`0.775`)**, GT Semantic Agreement stays at the top (`0.582`), and Random-Offset Detection stays strong (`AUROC = 0.733`, `BalAcc = 0.644`).

---

## 5. Analysis, Error Taxonomy & Discussion

### 5.1 Verdict on Hypotheses
- **H1 (Modality Gap & Structured ICL)**: **Strongly supported on Time Series; Refuted for Few-Shot ICL on Proteins** (while structured zero-shot is supported on both). Structured descriptors consistently beat raw inputs, but few-shot ICL is a double-edged sword that depends on whether target semantics are deducible from observable input descriptors.
- **H2 (Cross-Modal Latent Verbalization)**: **Partially supported with sharp geometric insights**. Zero-retrieval latent verbalization is clearly feasible—especially with `[w_dec, h̄]`, delivering 12× faster inference, top Chronos single-concept accuracy (`0.562`), and `+0.129` hard-OOD protein gains over $k$-NN. However, with $N=480$ training features and a non-negative ReLU/TopK SAE cone, algebraic compositionality (`6.7%` both) and linear sign-reversal (`8.7%`) remain far weaker than same-LLM *SAEVerbalizer*.
- **H3 (Causal Steering Complementarity)**: **Supported via Dual Read–Write framing**. Standard single-sentence hybrids fail to integrate opposite-signed Read and Write roles on time series, whereas explicitly disentangling input trigger and causal effect (`D3_Dual_ReadWrite`) achieves Pareto-dominant performance across causal fidelity and neighbor discrimination.
- **H4 (Evaluation Integrity)**: **Strongly supported**. Both Chen (2026) window-centering shortcuts (`0.873–1.000` explanation-free accuracy) and embedding-cosine template gaming were reproduced and mitigated.

### 5.2 Concrete Error Taxonomy (Verbatim Examples from Held-Out Test Features)

1. **Failure Mode A — Style-Induced Functional Hallucination (Protein `D1_Struct_FewShot_ICL`)**:
   - *Feature 4268 (Protein)* — **GT**: Odorant receptor (G-protein coupled receptor 1 family).
   - `D1_Struct_ZeroShot` (**GT Judge = 0.50**): *"This SAE feature detects internal sequences rich in hydrophobic residues and positively charged arginines (R), with a preference for tryptophan (W) and tyrosine (Y) nearby..."* (faithful biophysical description).
   - `D1_Struct_FewShot_ICL` (**GT Judge = 0.02**): *"Shared Swiss-Prot biological terms: kinase, catalytic, phosphorylation, binding, ATP. Representative function: Involved in protein serine/threonine kinase activity..."* (hallucinated kinase family copied from few-shot priors!).
   - `D2_Latent_DecoderPlusAct` (**GT Judge = 0.75**): *"Shared Swiss-Prot biological terms: coupled, g-protein, receptor, odorant. Representative function: Odorant receptor. Belongs to the G-protein coupled receptor 1 family."* — **Remarkably, ESM-2's latent space $[w_{\text{dec}}, \bar{h}]$ encodes evolutionary family membership that raw 31-aa motif stats cannot reveal!**
2. **Failure Mode B — Read–Write Polarity Conflict (Chronos-T5)**:
   - *Feature 2490 (Chronos)* — Activates on `upward_linear_trend` (slope `+3.22σ`), steers forecast downward (`Δlevel = -1.32σ, Δslope = -0.46σ`).
   - Standard `D3_Hybrid_Steering_ICL` describes only the upward trend (failing Axis 4 causal fidelity), whereas `D3_Dual_ReadWrite` writes: *"Input trigger: Steady positive linear trend with minor curvature... Causal forecast effect: shifts forecast DOWNWARD (Δlevel=-1.32σ, Δslope=-0.46σ)."*
3. **Failure Mode C — Latent Mode Collapse & Non-Negative Cone Asymmetry (D2)**:
   - `D2_Latent_DecoderOnly` achieves `Unique Exact Ratio = 0.425` (only 34/80 unique strings on both domains), snapping unfamiliar decoder directions onto frequent training attractors. Concatenating $\bar{h}_f$ reduces mode collapse (`Uniq = 0.500` Chronos, `0.613` Proteins). Under sign negation $-w_a$, vectors leave the ReLU-positive SAE decoder cone entirely, landing in out-of-distribution oscillatory attractors (`0.0%` stay original, `8.7%` flip to opposite).
4. **Failure Mode D — Metric Blindness (MiniLM Cosine vs. LLM Judge)**:
   - On proteins, `B0_Shuffled` scores `0.615` MiniLM cosine (higher than `D1_Struct_ZeroShot`'s `0.372`!) purely because shuffled Swiss-Prot templates share boilerplate phrasing (`"Shared Swiss-Prot biological terms..."`). Relying on embedding cosine alone would rank a *random permutation* above the best behavioral verbalizer!

### 5.3 Practical Guide: Choosing a Non-LLM SAE Verbalizer
- **For Continuous Time-Series / Physical Models** (concepts inferable from input dynamics): Use **`D3_Dual_ReadWrite`** (or `D1_Struct_FewShot_ICL` if causal steering is unavailable) for highest accuracy, discrimination, and mechanistic faithfulness.
- **For Biological Sequence Models Without External Metadata Lookup**: Use **`D1_Struct_ZeroShot`** for faithful, low-hallucination biophysical motif verbalization; avoid few-shot prompting with high-level ontology labels unless paired with retrieval/BLAST or latent-space decoding.
- **For Million-Feature Scalability or Recovering Latent Evolutionary/Family Semantics**: Train **`D2_Latent_DecoderPlusAct`** (`[w_dec, h̄]`) on a labeled seed set—12× faster at inference with zero corpus scans and strong hard-OOD generalization—using behavioral or causal verbalizers to verify top candidate features.

---

## 6. Limitations & Threats to Validity

1. **Test Sample Size & Single Training Seed**: We evaluated $n=80$ held-out features per domain (480 train features for D2). While bootstrap CIs and Holm-corrected permutation tests show strong statistical power for primary effects ($d = 0.42–1.37$), D2 projector training on larger dictionaries (5k–50k labeled features, closer to *SAEVerbalizer*'s scale) would likely reduce mode collapse and improve compositional addition.
2. **Single Verbalizer Backbone & Judge Family**: All verbalizers used `Qwen2.5-7B-Instruct` and all automated scoring used `Qwen3-14B` + `all-MiniLM-L6-v2`. Although the judge is larger and from a distinct generation family (and grounded in exact next-token logprobs plus objective ground-truth labels and empirical steering measurements), cross-family judge replication (e.g., Llama-3 / frontier API judges) and human domain-expert review remain important next steps.
3. **Protein Ground-Truth Reference Construction**: Protein reference descriptions were aggregated from top-activating Swiss-Prot annotations rather than residue-level InterPLM Swiss-Prot concept F1 spans; furthermore, 1/80 protein features had zero exact-zero negative eval proteins (producing a `NaN` in `det_margin` while leaving `det_bal_acc` and `det_auroc` fully finite).
4. **Dual Read–Write Ablation Scope**: Our follow-up `D3_Dual_ReadWrite` ablation was run on Chronos-T5 to test the Read–Write hypothesis; extending Dual Read–Write prompting to ESM-2 proteins (separating `"Sequence motif trigger"` from `"Causal amino-acid logit shift"`) is a direct next experiment.
5. **Linear vs. MLP Projector for Algebraic Equivariance**: Our 2-layer MLP projector maximized held-out verbalization quality but breaks linear sign equivariance; comparing against a constrained linear/low-rank projector or training with synthetic negation/sum augmentations is warranted.

---

## 7. Conclusions & Next Steps

Natural-language verbalization of SAE features in non-LLM models without native language data is **empirically feasible across both continuous time-series and discrete protein domains**, but succeeds only when respecting domain structure and mechanistic fidelity:
- **Structured domain encodings** bridge the raw modality gap, while **few-shot ICL must match observable input semantics** to prevent ontology hallucination.
- **Cross-modal latent verbalization** without token alignment is viable and 12× faster at inference when combining SAE decoder directions with mean activating states (`[w_dec, h̄]`), even recovering biological families invisible in short sequence windows.
- **Causal steering reveals a pervasive Read–Write dissociation** (37.1% opposite-signed directional features in Chronos-T5) that standard 1-sentence descriptions obscure, and that **explicit Dual Read–Write verbalization** cleanly resolves.
- **Shortcut-proof, multi-axis evaluation** (random-offset detection audited against explanation-free rules + position-debiased neighbor discrimination + causal steering fidelity) is mandatory to avoid the `0.87–1.00` structural shortcut trap and embedding-template illusion.

**Recommended Next Steps**:
1. Scale `D2_Latent_DecoderPlusAct` to 5,000+ auto-labeled features (bootstrapped via `D3_Dual_ReadWrite`) and test cross-layer / cross-SAE-width transfer on Chronos-T5-Base/Large and ESM-2-650M.
2. Extend `D3_Dual_ReadWrite` to proteins (`"Motif trigger"` + `"Causal logit effect"`) and genomic DNA models (`datasets/genomic_nt_subset/` with HyenaDNA / Nucleotide Transformer).
3. Train D2 projectors with explicit **compositional mixture augmentation** ($z_a w_a + z_b w_b$) and **contrastive anti-collision regularization** to eliminate latent mode collapse.

---

## 8. References

1. Meng, W., Guo, H., Jing, Y., Liu, D., Yao, Z., Wang, X., Hou, L., & Li, J. (2026). *SAEVerbalizer: Generating Explanations for Sparse Autoencoder Features via Representation Verbalization*. `arXiv:2608.13538`.
2. Yamamoto, Y., Yoshida, K., & Shimizu, R. (2026). *Interpreting Diffusion Model Activations in Natural Language (DAO)*. `arXiv:2611.28621`.
3. Karvonen, A., et al. (2025/2026). *Activation Oracles: Training and Evaluating LLMs as General-Purpose Activation Explainers*. `arXiv:2512.15674`.
4. Pan, A., Chen, L., & Steinhardt, J. (2026). *LatentQA: Teaching LLMs to Decode Activations into Natural Language*. ICLR 2026 (`arXiv:2412.08686`).
5. Ferrando, J., et al. (2026). *Language Models Can Explain Visual Features via Steering*. CVPR 2026 (`arXiv:2603.22593`).
6. Mishra, A. (2026). *Dissecting Chronos: Sparse Autoencoders Reveal Causal Feature Hierarchies in Time Series Foundation Models*. ICLR 2026 TSALM Workshop (`arXiv:2603.10071`).
7. Liu, B., & Xie, Y. (2026). *TSAE: Structured Sparse Autoencoders for Interpreting Time-Series Forecasting Models*. `arXiv:2610.04925`.
8. Oublal, K., et al. (2026). *TimeSAE: Causal Sparse Decoding for Faithful Explanations of Black-Box Time Series Models*. ICML 2026 (`arXiv:2601.09776`).
9. Simon, E., & Zou, J. (2025). *InterPLM: Discovering Interpretable Features in Protein Language Models via Sparse Autoencoders*. *Nature Methods* (`arXiv:2412.12101`).
10. Guan, H., He, J., & Zhang, J. (2025). *Sparse Autoencoders Reveal Interpretable Structure in Small Gene Language Models*. AI4X 2025 (`arXiv:2507.07486`).
11. Paulo, G., Mallen, A., Juang, C., & Belrose, N. (2025). *Automatically Interpreting Millions of Features in LLMs (`delphi`)*. ICML 2025 (`arXiv:2410.13928`).
12. McCann, J. F. (2026). *Descriptive Collision in SAE Auto-Interpretability*. `arXiv:2605.12874`.
13. Chen, X. (2026). *Scoring Explanations Without Reading Them: Structural Shortcuts in Auto-Interp Evaluation Data*. `arXiv:2610.37676`.
