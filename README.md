# Multi-Omics Cancer Driver Gene Prediction Pipeline

> **Production-ready preprocessing pipeline** that transforms raw patient tumor multi-omics data (RNA-Seq, DNA Methylation, Somatic Mutations) into harmonized 19-feature vectors ready for AI-based driver gene classification (Oncogene / TSG / Dual Role / Neutral).

---

## 🎯 Project Overview

This project implements the **data preprocessing backbone** for a multi-modal cancer driver gene prediction system. It takes raw sequencing data from patient tumor biopsies and produces clean, harmonized feature matrices that feed directly into downstream ML models (1D-CNN, XGBoost, or ensemble classifiers).

### The Problem

Cancer driver gene identification requires integrating three distinct molecular modalities:
| Modality | Data Type | Key Challenge |
|----------|-----------|---------------|
| **RNA-Seq** | Gene expression (log₂ counts) | Different scales across patients/genes |
| **DNA Methylation** | Probe-level β-values (0–1) | Probes → genes mapping; multiple probes per gene |
| **Somatic Mutations** | Variant classifications (MC3/MAF) | Sparse, categorical; needs one-hot encoding |

**This pipeline solves**: Identifier harmonization (TCGA 12-char barcodes), probe-to-gene mapping, mutation one-hot encoding, cross-modality merging, and feature scaling — all with **reproducible, serialized transformers** for production inference.

---

## 🏗️ Architecture: Two-Stage Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         STAGE 1: LOAD RAW DATA                              │
├─────────────────────────────────────────────────────────────────────────────┤
│  RNA-Seq (wide)          Methylation (wide)         Mutations (long)       │
│  genes × samples         probes × samples           MAF/VCF format         │
│        │                       │                       │                   │
│        ▼                       ▼                       ▼                   │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ MELT TO LONG FORMAT: Patient_ID, Gene_Symbol, RNA_Expression       │   │
│  │ MELT TO LONG FORMAT: Patient_ID, Probe_ID, Methylation_Beta        │   │
│  │ EXTRACT: Patient_ID, Gene_Symbol, Variant_Classification           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        STAGE 2: HARMONIZE & ENGINEER                        │
├─────────────────────────────────────────────────────────────────────────────┤
│  1. PROBE → GENE MAPPING                                                   │
│     • Merge methylation with Illumina 450K/EPIC probe-gene dictionary      │
│     • Average β-values per (Patient_ID, Gene_Symbol)                       │
│                                                                             │
│  2. MUTATION ONE-HOT ENCODING (17 columns + Is_Mutated)                    │
│     • Map MC3 effect names → 17 standardized columns                       │
│     • Binary flags: any mutation of type = 1                               │
│     • Is_Mutated = 1 if any of 17 columns = 1                              │
│                                                                             │
│  3. CROSS-MODALITY MERGE (outer join on Patient_ID + Gene_Symbol)          │
│     • Preserves all genes from all modalities                              │
│     • Missing RNA/Methylation → NaN (handled downstream)                   │
│     • Missing mutations → 0                                                │
│                                                                             │
│  4. RNA STANDARDIZATION (StandardScaler)                                   │
│     • Fit on training data → save as `rna_scaler.pkl`                      │
│     • Load for inference → identical transformation                        │
│                                                                             │
│  5. OUTPUT: 19-Feature Matrix                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Output: 19-Feature Vector per Gene per Patient

| # | Feature | Type | Description |
|---|---------|------|-------------|
| 1 | `Methylation_Beta` | float | Mean promoter methylation β-value (0–1) |
| 2 | `RNA_Expression` | float | **Standardized** log₂ expression (z-score) |
| 3 | `Is_Mutated` | binary | 1 if any pathogenic mutation in gene |
| 4–20 | `Mut_*` (17 cols) | binary | One-hot mutation type flags |

**Mutation Columns (17):**
```
Mut_3'Flank, Mut_3'UTR, Mut_5'Flank, Mut_5'UTR,
Mut_Frame_Shift_Del, Mut_Frame_Shift_Ins,
Mut_In_Frame_Del, Mut_In_Frame_Ins,
Mut_Intron, Mut_Missense_Mutation, Mut_Nonsense_Mutation,
Mut_Nonstop_Mutation, Mut_RNA, Mut_Silent,
Mut_Splice_Site, Mut_Translation_Start_Site
```

> **Schema Validation**: `verify_output.py` confirms column order matches `FEATURE_SCHEMA`.

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install pandas numpy scikit-learn joblib
```

### 2. Generate Mock Data (for testing)
```bash
python create_mock_data.py
# Creates: mock_rna.tsv, mock_meth.tsv, mock_mut.tsv, mock_probe.tsv
```

### 3. Run Full Pipeline
```bash
python pipeline.py \
    mock_rna.tsv \
    mock_meth.tsv \
    mock_mut.tsv \
    mock_probe.tsv \
    mock_features.csv
```

### 4. Verify Output
```bash
python verify_output.py
# Confirms scaler loaded + 19 feature columns match schema
```

---

## 📁 Input File Formats

### A. RNA-Seq Wide TSV (`mock_rna.tsv`)
| sample (gene) | TCGA-01-0001-01 | TCGA-01-0002-01 | ... |
|---------------|-----------------|-----------------|-----|
| TP53          | 10.2            | 9.8             | ... |
| BRCA1         | 8.5             | 8.7             | ... |

- **First column**: Gene symbol (header = `sample`)
- **Remaining columns**: Patient barcodes (TCGA 12-char format)
- **Values**: log₂-normalized expression

### B. Methylation Wide TSV (`mock_meth.tsv`)
| sample (probe) | TCGA-01-0001-01 | TCGA-01-0002-01 | ... |
|----------------|-----------------|-----------------|-----|
| cg00000001     | 0.23            | 0.45            | ... |
| cg00000002     | 0.78            | 0.12            | ... |

- **First column**: Illumina probe ID (header = `sample`)
- **Values**: β-values (0.0–1.0)

### C. Mutations Long TSV (`mock_mut.tsv`) — MC3 Format
| sample | chr | start | end | gene | effect | ... |
|--------|-----|-------|-----|------|--------|-----|
| TCGA-01-0001-01 | chr17 | 7577120 | 7577120 | TP53 | Missense_Mutation | ... |

**Required columns**: `sample`, `gene`, `effect`
- `effect` must match MC3 variant classifications (see mapping below)

### D. Probe-to-Gene Map TSV (`mock_probe.tsv`)
| id | gene | chrom | chromStart | chromEnd | strand |
|----|------|-------|------------|----------|--------|
| cg00000001 | TP53 | chr17 | 7577120 | 7577120 | + |

**Required columns**: `id` (probe), `gene` (HGNC symbol)

---

## 🔧 Production Usage

### Training (Fit Scaler)
```python
from pipeline import main

features = main(
    rna_path='data/rna_seq.tsv',
    methylation_path='data/methylation.tsv',
    mutation_path='data/mutations.tsv',
    probe_map_path='data/probe_gene_map.tsv',
    output_path='features_train.csv',
    scaler_path='rna_scaler.pkl',
    fit_scaler=True  # ← Fits & saves scaler
)
```

### Inference (Load Scaler)
```python
features = main(
    rna_path='new_patient/rna.tsv',
    methylation_path='new_patient/meth.tsv',
    mutation_path='new_patient/mut.tsv',
    probe_map_path='data/probe_gene_map.tsv',  # Same reference map
    output_path='features_inference.csv',
    scaler_path='rna_scaler.pkl',  # ← Loads existing scaler
    fit_scaler=False
)
```

### Direct Stage 2 Access
```python
from stage1_load import load_rnaseq_wide, load_methylation_wide, load_mutations_long, load_probe_gene_map
from stage2_harmonize import run_stage2

rna = load_rnaseq_wide('rna.tsv')
meth = load_methylation_wide('meth.tsv')
mut = load_mutations_long('mut.tsv')
probe_map = load_probe_gene_map('probe_map.tsv')

features = run_stage2(
    rna, meth, mut, probe_map,
    scaler_path='rna_scaler.pkl',
    fit_scaler=False
)
```

---

## 🧬 MC3 Effect → Column Mapping

| MC3 `effect` | Feature Column |
|--------------|----------------|
| `Missense_Mutation` | `Mut_Missense_Mutation` |
| `Nonsense_Mutation` | `Mut_Nonsense_Mutation` |
| `Frame_Shift_Del` | `Mut_Frame_Shift_Del` |
| `Frame_Shift_Ins` | `Mut_Frame_Shift_Ins` |
| `In_Frame_Del` | `Mut_In_Frame_Del` |
| `In_Frame_Ins` | `Mut_In_Frame_Ins` |
| `Splice_Site` | `Mut_Splice_Site` |
| `Silent` | `Mut_Silent` |
| `3'Flank` | `Mut_3'Flank` |
| `3'UTR` | `Mut_3'UTR` |
| `5'Flank` | `Mut_5'Flank` |
| `5'UTR` | `Mut_5'UTR` |
| `Intron` | `Mut_Intron` |
| `RNA` | `Mut_RNA` |
| `Nonstop_Mutation` | `Mut_Nonstop_Mutation` |
| `Translation_Start_Site` | `Mut_Translation_Start_Site` |

> Unmapped effects (e.g., `Targeted_Region`, `IGR`, `In_Frame_Del`) are silently dropped.

---

## 📦 Project Structure

```
BE Project/
├── pipeline.py              # Main entry point (Stage 1 → 2)
├── stage1_load.py           # Raw data loaders (wide → long)
├── stage2_harmonize.py      # Feature engineering core
├── create_mock_data.py      # Synthetic data generator
├── verify_output.py         # Schema & scaler validation
├── rna_scaler.pkl           # Serialized StandardScaler (after fit)
├── mock_*.tsv               # Generated test data
├── mock_features.csv        # Pipeline output (21 cols: 2 IDs + 19 features)
└── README.md                # This file
```

---

## ✅ Validation Checklist

Run `verify_output.py` to confirm:
- [ ] `rna_scaler.pkl` loads correctly (mean/scale printed)
- [ ] Output CSV has exactly 19 feature columns in correct order
- [ ] Column names match `FEATURE_SCHEMA` exactly
- [ ] No unexpected columns present

---

## 🔮 Next Steps / Roadmap

### Phase 1: Model Training (Immediate)
| Task | Description |
|------|-------------|
| **Label Acquisition** | Curate known driver genes (Oncogene/TSG/Dual) from COSMIC, OncoKB, TSGene |
| **Train 1D-CNN** | PyTorch model: `Conv1d → BatchNorm → ReLU → GlobalPool → Linear(4)` |
| **Train XGBoost** | Cost-sensitive (scale_pos_weight), balanced class weights |
| **Threshold Tuning** | Optimize per-class τ (F2-score for rare drivers) on validation set |
| **SHAP Integration** | TreeSHAP for XGBoost; GradientSHAP for CNN |

### Phase 2: Deployment & API
| Task | Description |
|------|-------------|
| **FastAPI Service** | `/predict` endpoint: accepts 19-feature matrix → returns 4-class probabilities |
| **Model Serialization** | TorchScript / ONNX export for CNN; joblib for XGBoost |
| **Streamlit Dashboard** | Upload CSVs → run pipeline → show ranked driver table + SHAP waterfall plots |
| **Dockerize** | Multi-stage build: Python 3.11 slim, pinned dependencies |

### Phase 3: Robustness & Scale
| Task | Description |
|------|-------------|
| **Missing Data Strategy** | Impute missing methylation (k-NN) / RNA (median per gene) |
| **Batch Correction** | ComBat / Harmony for multi-cohort integration |
| **Probe Map Versioning** | Support hg19/hg38, 450K/EPIC arrays via config |
| **Distributed Processing** | Dask/Ray for >10K patients |
| **Unit Tests** | pytest fixtures for each stage; schema validation in CI |

### Phase 4: Clinical Translation
| Task | Description |
|------|-------------|
| **Regulatory Documentation** | Model cards, data sheets, intended use statement |
| **Prospective Validation** | Retrospective cohort → prospective trial design |
| **Explainability Reports** | Per-gene PDF: SHAP values + literature evidence + pathway context |

---

## 📚 Key References

1. **MC3 Mutation Format** — [MC3 Public MAF Specification](https://gdc.cancer.gov/about-data/publications/mc3-2017)
2. **Illumina 450K Probe Annotation** — GPL13534 / GPL16304
3. **TCGA Barcode Format** — 12-char patient identifier (e.g., `TCGA-01-0001-01`)
4. **Driver Gene Databases** — COSMIC Cancer Gene Census, OncoKB, TSGene 2.0, IntOGen

---

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/amazing-feature`
3. Add tests for new functionality
4. Ensure `verify_output.py` passes
5. Submit Pull Request

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## 👥 Team / Contact

| Role | Contact |
|------|---------|
| **Lead Bioinformatics** | [Name] — email@domain.com |
| **ML Engineering** | [Name] — email@domain.com |
| **Clinical Liaison** | [Name] — email@domain.com |

> **Built for**: Precision oncology tumor boards, molecular pathology labs, and cancer genomics research teams.