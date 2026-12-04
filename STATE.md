# Research State

- Current phase: `None`
- Pipeline completed: `True`

## Previous phases

resource_finder (succeeded), experiment_runner (succeeded)

## Current phase context

- Phase: `experiment_runner`
- Status: `completed`
- Started: `2026-12-04T13:11:20.654316Z`
- Next steps:
  - Validate the report and experimental artifacts before finalizing.

## Workspace check

- Root: `/net/spaces/scratch/chenhao/NeuriCo/workspaces/verbalizers-for-saes-in-non-llm-models-6fe6-agy`
- Directory usable: `True`

## Output validation

- Valid: `True`
- Expected: `REPORT.md`
- Missing: None
- Outside workspace: None

## Agent notes

<!-- NEURICO_AGENT_NOTES_START -->
### resource_finder
<!-- NEURICO_AGENT_NOTES_START:resource_finder -->
- **Current phase & completion**: `resource_finder` COMPLETED. All expected deliverables exist and are verified: `papers/` (14 PDFs + `papers/README.md`), `datasets/` (5 downloaded datasets/public SAEs + `datasets/.gitignore` + `datasets/README.md` + `datasets/samples/`), `code/` (6 cloned repos + `code/README.md`), `literature_review.md`, `resources.md`, and `.resource_finder_complete`.
- **Direction budget (top 3 selected; 3 pruned)**:
  - **KEEP D1 (19.0/20)**: *In-Context / Few-Shot Structured Behavioral Verbalizer* — compares raw non-LLM tokens vs. structured domain summaries (time-series stats/FFT/changepoints; protein motifs/properties) + few-shot ICL + contrastive negative exemplars.
  - **KEEP D2 (19.0/20)**: *Cross-Modal Representation-Space SAE Verbalizer* — lightweight trainable projector ($P_\phi: \mathbb{R}^{d_{\text{non-LLM}}} \to \mathbb{R}^{d_{\text{LLM}}}$) + norm-matched placeholder injection + partial/LoRA LLM fine-tuning (extending *SAEVerbalizer* 2608.13538 & *DAO* 2611.28621), tested on held-out features, joint compositional injection, and direction reversal.
  - **KEEP D3 (19.0/20)**: *Causal / Steering-Informed Hybrid Verbalizer + Shortcut-Proof Multi-Axis Evaluation* — combines behavioral summaries with causal feature-steering output shifts (Chronos forecast $\Delta\hat{y}$, ESM-2 logit shifts; inspired by *Vision-Interp* 2603.22593 & *Dissecting Chronos* 2603.10071), evaluated across 4 axes: (1) GT concept F1/similarity, (2) random-offset natural-window detection vs. shuffled & explanation-free baselines (*Chen 2026* 2610.37676), (3) nearest-neighbor discrimination & descriptive collision rate (*McCann 2026* 2605.12874), and (4) causal steering fidelity.
  - **PRUNED**: D4 Evo-2 7B/40B + Goodfire SAE (14.5/20; high StripedHyena2/FP8 H100 barrier), D5 AVPO input-text inversion DPO (13.5/20; non-LLM floats/aa strings lack native source text), D6 End-to-end unsupervised NLA / retraining target non-LLM (11.5/20; modifies base model, prohibitive cost).
- **Key resources & evidence paths**:
  - Primary fitted non-LLM domain (Time Series): `amazon/chronos-t5-small` (to fit TopK SAEs via `code/dictionary_learning/`) + synthetic diagnostic suite + `datasets/ett/` (`ETTh1/2`, `ETTm1/2`, 0 nulls) + `datasets/timeseries_exam/` (`AutonLab/TimeSeriesExam1`, 746 rows).
  - Secondary public-SAE domain (Proteins): `facebook/esm2_t6_8M_UR50D` + public pretrained `datasets/interplm_esm2_8m_sae/` (`Elana/InterPLM-esm2-8m`, layers 1–6, 10,240 features/layer) + `datasets/swissprot_clap/` (541k reviewed sequences + functional descriptions) + `code/interPLM/`.
  - Optional genomic reference: `datasets/genomic_nt_subset/` (`promoter_tata`, `enhancers`, `splice_sites_all`).
  - Verbalizer/eval reference code: `code/activation_oracles/`, `code/latentqa/`, `code/delphi/`, `code/vision-interp/`, `code/dictionary_learning/`.
- **Next phase (`experiment_runner`) concrete steps**:
  1. Run GPU jobs via DSI Slurm (`sbatch` on `general` partition; login node has no GPU; follow `.agents/skills/dsi-slurm-native/SKILL.md`). Install `torch`, `transformers`, `peft`, `accelerate`, `chronos-forecasting`, `scipy`, `scikit-learn`, `sentence-transformers` in `.venv` via `uv add --project .`.
  2. Fit TopK SAEs on `amazon/chronos-t5-small` (mid- & final-encoder layers) using synthetic diagnostic time series (12+ ground-truth concepts + compositions) + ETT, and extract activations for `datasets/interplm_esm2_8m_sae/layer_4/ae_normalized.pt` on a stratified 5k–10k `SwissProtCLAP` subset.
  3. Implement and benchmark D1 (zero-shot raw, structured summary, few-shot contrastive ICL), D2 (cross-modal projector + LoRA/downstream LLM verbalizer on held-out features + joint/sign-reversal interventions), and D3 (causal steering-only & steering-informed hybrid verbalizer).
  4. Evaluate all methods on the 4-axis shortcut-proof & collision-aware protocol (including shuffled-explanation and explanation-free controls).
- **Known gaps/notes**: `yamanoko/dao` repo is currently an empty "coming soon" placeholder and `SAEVerbalizer` has no public repo yet; both architectures are straightforward to implement atop `code/activation_oracles/`.
<!-- NEURICO_AGENT_NOTES_END:resource_finder -->

### experiment_runner
<!-- NEURICO_AGENT_NOTES_START:experiment_runner -->
- **Current phase & completion**: `experiment_runner` COMPLETED across all phases (Stages A, B, C, Follow-up Read–Write Ablation, Stage D Statistical Analysis & Figures, Phase 5 Validation, Phase 6 Documentation). All Slurm jobs finished cleanly (`squeue` empty) and every job directory under `dsi-slurm-artifacts/` contains a valid `job.json` (19 bundles total).
- **Verified key findings**:
  - **Stage A (Non-LLM SAEs)**: Fitted TopK SAEs on `amazon/chronos-t5-small` ($d_{\text{SAE}}=4096, k=32$, Layer 5 $R^2=0.8934$, 0% dead, forecast recovery fidelity `0.9992`, 480 train / 80 held-out test features); profiled public `Elana/InterPLM-esm2-8m` Layer 4 SAE on `facebook/esm2_t6_8M_UR50D` over 5,000 `SwissProtCLAP` proteins (2,121 active features, coherence `0.511`, 480 train / 80 test, zero Swiss-Prot text leakage in behavioral prompts).
  - **D1 Behavioral / Few-Shot ICL**: On Chronos-T5, `D1_Struct_FewShot_ICL` achieves best behavioral scores (`GT_Judge=0.585`, `Det_BalAcc=0.762`, `Det_AUROC=0.833`, `Disc_Acc=0.750`, Holm $p<0.0001$ vs. `B2_Raw_ZeroShot` `0.509`). On ESM-2 Proteins, few-shot Swiss-Prot targets cause style-induced family hallucination (`GT_Judge` drops `0.517 → 0.324`, $d=-1.18$, Holm $p<0.0001$), making `D1_Struct_ZeroShot` the strongest behavioral protein verbalizer (`GT_Judge=0.517`, `Det_AUROC=0.667`, `Disc_Acc=0.637`).
  - **D2 Cross-Modal Latent Verbalizer**: Zero-retrieval MLP projector + Layer-1 norm-matched `?` injection + downstream LoRA (`Qwen2.5-7B-Instruct`) runs 12× faster at inference (`10.0s` vs `121.0s`). Pairing `[w_dec, h̄]` (`D2_Latent_DecoderPlusAct`) achieves highest Chronos single-concept accuracy (`0.562`) and boosts protein `GT_Judge` from `0.303 → 0.472` ($d=+0.56$, Holm $p<0.0001$), beating `B3_kNN_Decoder` by `+0.129` on hard OOD features (`max_train_cos < 0.273`). Algebraic probes on Chronos `D2` yield partial joint composition (`56.7%` either / `6.7%` both) and low linear sign-reversal equivariance (`8.7%` opposite, `0.0%` original) due to ReLU cone non-negativity.
  - **D3 Causal Steering & Read–Write Dissociation**: `D3_Steering_Only` dominates causal fidelity (`0.770` Chronos, `0.826` Proteins, Holm $p<0.0001$). Discovering that `37.1%` (13/35) of directional Chronos features steer forecasts opposite to their input trigger, our follow-up `D3_Dual_ReadWrite` ablation (Job `2357608`) resolves the Read–Write trade-off: `Causal=0.840` (`98.5%` directional acc), `Disc_Acc=0.775` (overall best), `GT_Judge=0.582`, `Det_AUROC=0.733`.
  - **Shortcut & Collision Audits**: Explanation-free logistic rules score `0.938` (Chronos) and `1.000` (Proteins) on naive peak-centered + highlighted windows (`0.873` on proteins even without highlighting); random-offset windows eliminate leakage (`0.562` / `0.517`, `B0_Shuffled` `0.544` / `0.479`).
- **Deliverables & verified paths**: `REPORT.md`, `README.md`, `planning.md`, `results/statistical_summary.json`, `results/{chronos,protein}/{feature_profiles,verbalizations_prompt,verbalizations_latent,evaluation_results}.json`, `results/chronos/ablation_dual_readwrite.json`, `figures/fig{1..6}_*.png`, and `src/verify_artifacts.py` (all checks passed).
<!-- NEURICO_AGENT_NOTES_END:experiment_runner -->

<!-- NEURICO_AGENT_NOTES_END -->
