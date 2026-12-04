# Research State

- Current phase: `None`
- Pipeline completed: `False`

## Previous phases

resource_finder (succeeded), experiment_runner (failed)

## Current phase context

- Phase: `experiment_runner`
- Status: `failed`
- Started: `2026-12-04T02:37:39.681967Z`
- Next steps:
  - Validate the report and experimental artifacts before finalizing.

## Workspace check

- Root: `/net/spaces/scratch/chenhao/NeuriCo/workspaces/verbalizers-for-saes-in-non-llm-models-6fe6-agy`
- Directory usable: `True`

## Output validation

- Valid: `False`
- Expected: `REPORT.md`
- Missing: `REPORT.md`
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
- **Current phase**: Stage A (Non-LLM SAE fitting & profiling) COMPLETED for both domains; Stage B (Verbalizers D1, D2, D3) RUNNING in parallel across 4 Slurm GPUs (`2357578`, `2357584`, `2357585`, `2357586`).
- **Stage A key verified results**:
  - **Time Series (`amazon/chronos-t5-small` + fitted TopK SAE, $d_{\text{SAE}}=4096, k=32$, 1.01M train tokens)**: Layer 3 $R^2=0.9200$, 0.0% dead features, forecast recovery fidelity=1.000; Layer 5 (primary) $R^2=0.8934$, 0.0% dead features, forecast recovery fidelity=0.9992 (`clean_nmse=0.241`, `sae_recon_nmse=0.243`, `zero_ablate_nmse=3.927`). 2,235 active candidate features; 480 train / 80 held-out test features (48 single-concept, 16 composite, 16 real-ETT; median `max_train_cos=0.314`, mean causal forecast steering consistency `+0.421`). Saved in `results/chronos/`.
  - **Proteins (`facebook/esm2_t6_8M_UR50D` + public `InterPLM` Layer 4 SAE, $d_{\text{SAE}}=10{,}240$)**: Profiled on 5,000 stratified SwissProtCLAP proteins (3,800 train / 1,200 eval). 2,121 active candidate features; 480 train / 80 held-out test features (matched Swiss-Prot coherence `0.511`, median `max_train_cos=0.273`, mean causal ESM-2 logit steering `|Δlogit|=1.035`). Saved in `results/protein/`.
- **Resolved runtime issues**: Compute nodes lack outbound internet -> pre-downloaded all HF models into shared `HF_HOME` and enabled `HF_HUB_OFFLINE=1` + `use_kernels=False` (`transformers 5.26`). Caught & fixed 4096-token truncation in few-shot prompts (`max_length=12288` + compact 4-shot exemplars + non-truncation assertion).
- **Next steps**: Complete Stage B verbalizations, launch Stage C (`Qwen3-14B` 4-axis shortcut-proof evaluation), run Stage D statistical analysis + figures, and write final `REPORT.md` and `README.md`.
<!-- NEURICO_AGENT_NOTES_END:experiment_runner -->

<!-- NEURICO_AGENT_NOTES_END -->
