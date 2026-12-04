# Downloaded Datasets & Public Pretrained Non-LLM SAEs

This directory contains datasets and public pretrained Sparse Autoencoder (SAE) checkpoints for studying **Verbalizers for SAEs in non-LLM Models**. Large data files and model weights are excluded from git via `datasets/.gitignore`; small sample files are preserved in `datasets/samples/` for quick inspection.

---

## 1. ETT Time-Series Benchmark (`datasets/ett/`)

### Overview
- **Source**: [zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset) (`ETT-small`)
- **Size**: 4 CSV files (~24.1 MB total): `ETTh1.csv` (17,420 rows), `ETTh2.csv` (17,420 rows), `ETTm1.csv` (69,680 rows), `ETTm2.csv` (69,680 rows), 8 columns each (`date`, `HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL`, `OT`), 0 missing values.
- **Format**: CSV (hourly and 15-minute electricity transformer temperature + 6 load variates).
- **Task**: Real-world time-series forecasting & mechanistic interpretability benchmark (used in *Dissecting Chronos*, 2603.10071, and *TSAE*, 2610.04925).
- **License**: MIT / Apache-2.0 (ETDataset repository).

### Download Instructions
```bash
mkdir -p datasets/ett
for f in ETTh1.csv ETTh2.csv ETTm1.csv ETTm2.csv; do
  curl -sSL "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/${f}" -o "datasets/ett/${f}"
done
```

### Loading the Dataset
```python
import pandas as pd
df = pd.read_csv("datasets/ett/ETTh1.csv")
# Univariate series for Chronos-T5: df["OT"].values (or any of the 7 load/temp channels)
```

### Sample Data
See [ETTh1_sample.csv](samples/ETTh1_sample.csv):
```csv
date,HUFL,HULL,MUFL,MULL,LUFL,LULL,OT
2016-07-01 00:00:00,5.8270,2.0090,1.5990,0.4620,4.2030,1.3400,30.5310
2016-07-01 01:00:00,5.6930,2.0760,1.4920,0.4260,4.1420,1.3710,27.7870
```

### Notes
- Pair with a synthetic diagnostic time-series suite (trends, seasonality, level shifts, volatility regimes, frequency sweeps, spikes/anomalies — see *Dissecting Chronos*, 2603.10071) for ground-truth concept labeling and causal forecast-steering evaluation on `amazon/chronos-t5-small` / `amazon/chronos-t5-base`.

---

## 2. TimeSeriesExam1 (`datasets/timeseries_exam/`)

### Overview
- **Source**: HuggingFace `AutonLab/TimeSeriesExam1`
- **Size**: 746 time-series reasoning examples (~8.9 MB parquet).
- **Format**: HuggingFace Dataset (`datasets.load_from_disk`).
- **Task**: Concept-labeled univariate time series (length 1,024) spanning 5 high-level categories:
  - `Pattern Recognition` (362: Cycle Recognition 129, Trend Recognition 108, Stationarity Detection 57, AR/MA recognition 25, etc.)
  - `Similarity Analysis` (120: Shape 83, Distributional 37)
  - `Anolmaly Detection` (108: General Anomaly Detection)
  - `Noise Understanding` (84: SNR 51, First Two Moment Recognition 28, etc.)
  - `Causality Analysis` (72: Granger Causality)
- **Splits**: `test` (746 rows).
- **License**: CC-BY-4.0 / Apache-2.0 (see HuggingFace dataset card).

### Download Instructions
```python
from datasets import load_dataset
ds = load_dataset("AutonLab/TimeSeriesExam1")
ds.save_to_disk("datasets/timeseries_exam")
```

### Loading the Dataset
```python
from datasets import load_from_disk
ds = load_from_disk("datasets/timeseries_exam")["test"]
```

### Sample Data
See [timeseries_exam_samples.json](samples/timeseries_exam_samples.json). Each item includes `ts` / `ts1` / `ts2`, `category`, `subcategory`, `relevant_concepts`, `question`, `options`, and `answer`.

### Notes
- Provides externally curated, concept-tagged time series for out-of-distribution evaluation of Chronos-T5 SAE verbalizers without relying solely on our own synthetic generator.

---

## 3. InterPLM Public Pretrained ESM-2 SAEs (`datasets/interplm_esm2_8m_sae/`)

### Overview
- **Source**: HuggingFace `Elana/InterPLM-esm2-8m` (from *InterPLM*, Simon & Zou, 2412.12101)
- **Size**: 6 layers (`layer_1` through `layer_6`), `ae_normalized.pt` (~26.3 MB each; ~158 MB total) + `config.json`.
- **Format**: PyTorch checkpoints (`ae_normalized.pt`) compatible with `code/interPLM`.
- **Architecture**: Base model `facebook/esm2_t6_8M_UR50D` (`esm_dim = 320`, `expansion_factor = 32`, `feature_dim = 10,240` sparse features per layer).
- **Task**: Ready-to-use public pretrained SAEs on a non-LLM biological sequence model (protein amino-acid sequences with zero native human language data).
- **License**: MIT (InterPLM).

### Download Instructions
```python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Elana/InterPLM-esm2-8m",
    local_dir="datasets/interplm_esm2_8m_sae",
    allow_patterns=["README.md", "config.json", "layer_*/ae_normalized.pt", "layer_*/config.json"],
)
```

### Loading the Pretrained SAE
```python
import torch
ckpt = torch.load("datasets/interplm_esm2_8m_sae/layer_4/ae_normalized.pt", map_location="cpu")
# Or via InterPLM helper utilities in code/interPLM/
```

### Notes
- Layer 4 (`layer_4/ae_normalized.pt`) is the primary reference layer analyzed in the InterPLM paper (up to 2,548 features strongly aligned with Swiss-Prot biological concepts).
- Larger ESM-2-650M SAEs are also publicly available at `Elana/InterPLM-esm2-650m` (104.9 MB/layer) if needed for scaling experiments.

---

## 4. SwissProtCLAP Protein Sequence–Description Dataset (`datasets/swissprot_clap/`)

### Overview
- **Source**: HuggingFace `vinesmsuic/SwissProtCLAP`
- **Size**: 541,159 reviewed Swiss-Prot proteins (~175.1 MB across 2 parquet shards).
- **Format**: HuggingFace Dataset (`datasets.load_from_disk`).
- **Columns**: `UniProt ID`, `Protein Sequence` (median length 337 aa), `Functional Description` (curated natural-language biological function, localization, family, and domain text).
- **Splits**: `train` (541,159 rows).
- **Task**: Ground-truth protein sequence + natural-language functional description dataset for extracting ESM-2 / InterPLM SAE activations, constructing feature-level ground-truth descriptions, and evaluating biological SAE verbalizers.

### Download Instructions
```python
from datasets import load_dataset
ds = load_dataset("vinesmsuic/SwissProtCLAP")
ds.save_to_disk("datasets/swissprot_clap")
```

### Loading the Dataset
```python
from datasets import load_from_disk
ds = load_from_disk("datasets/swissprot_clap")["train"]
```

### Sample Data
See [swissprot_clap_samples.json](samples/swissprot_clap_samples.json):
```json
{
  "UniProt ID": "P0C9F0",
  "Protein Sequence": "MVRLFYNPIKYLFYRRSCKKRLRKALKKLNFYHPPKECCQIYRLLENAPGGTYFIT...",
  "Functional Description": "Plays a role in virus cell tropism, and may be required for efficient virus replication in macrophages. Belongs to the asfivirus MGF 100 family."
}
```

### Notes
- Subsampling 5,000–20,000 diverse proteins (e.g., stratified by protein family or length ≤ 512 aa) is more than sufficient for fast ESM-2-8M activation collection and InterPLM SAE feature verbalization experiments on a single GPU.

---

## 5. Nucleotide Transformer Genomic Benchmark Subset (`datasets/genomic_nt_subset/`)

### Overview
- **Source**: HuggingFace `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`
- **Size**: ~17.6 MB across 3 canonical genomic regulatory tasks:
  - `promoter_tata`: train 5,062 / test 212 (binary: TATA-box promoter vs. negative)
  - `enhancers`: train 30,000 / test 3,000 (binary: enhancer vs. non-enhancer)
  - `splice_sites_all`: train 30,000 / test 3,000 (3-class: splice donor / acceptor / neither)
- **Format**: Parquet (`sequence`, `name`, `label`, `task`).
- **Task**: Optional secondary genomic DNA benchmark for verifying generalization to DNA language models (e.g., `LongSafari/hyenadna-small-32k-seqlen-hf` or `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species`).

### Download Instructions
```python
from huggingface_hub import hf_hub_download
for task in ["promoter_tata", "enhancers", "splice_sites_all"]:
    for split in ["train.parquet", "test.parquet"]:
        hf_hub_download(
            repo_id="InstaDeepAI/nucleotide_transformer_downstream_tasks_revised",
            repo_type="dataset",
            filename=f"{task}/{split}",
            local_dir="datasets/genomic_nt_subset",
        )
```

### Loading the Dataset
```python
import pandas as pd
df = pd.read_parquet("datasets/genomic_nt_subset/promoter_tata/train.parquet")
```

### Sample Data
See [genomic_nt_samples.json](samples/genomic_nt_samples.json).
