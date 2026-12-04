# Verbalizers for Sparse Autoencoders in Non-LLM Models

Systematic feasibility study, cross-paradigm benchmark, and shortcut-proof evaluation framework for natural-language verbalization of Sparse Autoencoder (SAE) features in non-LLM scientific models without native language data—spanning a **newly fitted TopK SAE** on a time-series foundation model (`amazon/chronos-t5-small`) and a **public pretrained SAE** on a protein language model (`facebook/esm2_t6_8M_UR50D` + `Elana/InterPLM-esm2-8m`).

For full methodology, statistical tables, error analysis, and publication figures, see **[REPORT.md](REPORT.md)**.

## Key Findings

- **Structured Descriptors Bridge the Modality Gap, but Few-Shot ICL Hallucinates Unobservable Ontologies**: On Chronos-T5 time series, structured descriptors + contrastive 5-shot ICL (`D1_Struct_FewShot_ICL`) reaches `0.762` random-offset detection balanced accuracy (`0.833` AUROC) vs. `0.509` (`0.512` AUROC) for raw numerical arrays ($d = +1.10$, Holm $p < 0.0001$). On ESM-2 proteins, however, few-shot Swiss-Prot targets induce severe family-name hallucination (`GT Judge` drops from `0.517` for `D1_Struct_ZeroShot` to `0.324`, $d = -1.18$, Holm $p < 0.0001$), making `D1_Struct_ZeroShot` the strongest behavioral protein verbalizer (`0.637` neighbor discrimination, `0.667` detection AUROC).
- **Cross-Modal Latent Verbalization (`D2`) Works Without Token Alignment—and Runs 12× Faster—When Combining `[w_dec, h̄]`**: A 2-layer MLP projector injecting non-LLM SAE vectors into `Qwen2.5-7B-Instruct` (Layer 1 norm-matched `?` tokens + downstream LoRA) requires **zero example retrieval at inference** (`10.0s` vs. `121.0s` on 80 Chronos features), achieves the highest Chronos single-concept accuracy (`0.562`), and on proteins jumps from `0.303 → 0.472` GT Judge ($d = +0.56$, Holm $p < 0.0001$) when adding mean activating state $\bar{h}_f$, outperforming $k$-NN decoder retrieval by `+0.129` on hard out-of-distribution features (`max_train_cos < 0.273`).
- **Non-LLM SAEs Exhibit a Pervasive "Read–Write Dissociation" Resolved by Dual Read–Write Verbalization**: In Chronos-T5, **37.1% (13/35)** of directional features steer forecasts in the *opposite* direction of their activating input (mean-reversion/saturation brakes), causing standard 1-sentence hybrids to score only `0.435` on causal fidelity. Explicitly separating `"Input trigger: ... Causal forecast effect: ..."` (`D3_Dual_ReadWrite`) raises causal fidelity to **`0.840`** (`98.5%` directional accuracy) while achieving the highest neighbor discrimination (**`0.775`**) and preserving top-tier GT alignment (`0.582`).
- **Structural Shortcut & Collision Audits Are Mandatory**: An explanation-free logistic rule scores **`0.938`** (Chronos) and **`1.000`** (Proteins) balanced accuracy on naive peak-centered + highlighted windows (and `0.873` on proteins even without highlighting). Our random-offset natural-window protocol drives explanation-free and shuffled controls to chance (`0.479–0.562`), while position-debiased nearest-neighbor A/B discrimination cuts through embedding-cosine template gaming.

## Project Structure

```text
├── REPORT.md                     # Primary research report with full tables, stats & embedded figures
├── planning.md                   # Pre-registered motivation, hypotheses, direction budget & plan
├── literature_review.md          # Literature synthesis of 14 papers across 3 pillars
├── resources.md                  # Catalog of downloaded papers, datasets, public SAEs & repos
├── pyproject.toml                # Isolated uv/venv dependency specification
├── src/
│   ├── ts_data.py                # Synthetic 12-concept + composite generator, ETT & TimeSeriesExam1 loaders
│   ├── chronos_utils.py          # Exact Chronos MeanScaleUniformBins tokenizer & TopK SAE
│   ├── protein_utils.py          # InterPLM SAE loader & physicochemical/motif descriptors
│   ├── stage_a_chronos.py        # Stage A1: Chronos TopK SAE fitting, profiling & forecast steering
│   ├── stage_a_protein.py        # Stage A2: ESM-2 + InterPLM L4 profiling & causal logit steering
│   ├── stage_b_prompt_verbalizers.py  # Stage B1: B0, B2, B3, D1 (0/few-shot), D3 (steer/hybrid)
│   ├── stage_b_latent_verbalizer.py   # Stage B2: D2 cross-modal projector + LoRA + algebraic probes
│   ├── stage_c_evaluate.py       # Stage C: 4-axis shortcut-proof Qwen3-14B & MiniLM evaluation
│   ├── exp_readwrite_ablation.py # Follow-up: Chronos Dual Read-Write hybrid ablation
│   ├── stage_d_analyze_and_plot.py    # Stage D: Bootstrap CIs, permutation tests & 6 figures
│   └── verify_artifacts.py       # Automated integrity, zero-leakage & artifact validation
├── scripts/                      # DSI Slurm sbatch scripts + safe submit/wait wrapper (slurm_run.sh)
├── results/                      # Saved SAEs, feature profiles, verbalizations, evals & stats JSONs
├── figures/                      # 6 publication-quality PNG figures
└── dsi-slurm-artifacts/          # Complete Slurm logs & job.json records for every submitted job
```

## How to Reproduce (DSI Slurm Cluster)

```bash
# 1. Activate isolated environment (dependencies managed in pyproject.toml)
source .venv/bin/activate

# 2. Stage A: Fit Chronos-T5 TopK SAEs & profile ESM-2 InterPLM SAE (parallel 1-GPU jobs)
bash scripts/slurm_run.sh \
  "scripts/stage_a_chronos.sbatch::Stage A1 Chronos SAE & steering" \
  "scripts/stage_a_protein.sbatch::Stage A2 ESM-2 InterPLM profiling & steering"

# 3. Stage B: Run behavioral/causal (D1/D3) and cross-modal latent (D2) verbalizers
bash scripts/slurm_run.sh \
  "scripts/stage_b_prompt_chronos.sbatch::Stage B1 Chronos prompt verbalizers" \
  "scripts/stage_b_prompt_protein.sbatch::Stage B1 Protein prompt verbalizers" \
  "scripts/stage_b_latent_chronos.sbatch::Stage B2 Chronos D2 latent verbalizer" \
  "scripts/stage_b_latent_protein.sbatch::Stage B2 Protein D2 latent verbalizer"

# 4. Stage C & Follow-Up: 4-axis shortcut-proof evaluation (Qwen3-14B) + Read-Write ablation
bash scripts/slurm_run.sh \
  "scripts/stage_c_eval_chronos.sbatch::Stage C1 Chronos evaluation" \
  "scripts/stage_c_eval_protein.sbatch::Stage C2 Protein evaluation" \
  "scripts/exp_readwrite.sbatch::Chronos Dual Read-Write ablation"

# 5. Stage D & Validation: Statistical analysis, figures, and integrity checks
bash scripts/slurm_run.sh "scripts/stage_d.sbatch::Stage D analysis and figures"
.venv/bin/python src/verify_artifacts.py
```
