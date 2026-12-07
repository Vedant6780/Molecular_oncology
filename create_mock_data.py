"""
Create mock data files matching your exact formats for testing.
Run: python create_mock_data.py
"""
import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

# ============================================================
# CONFIG
# ============================================================
N_PATIENTS = 20
N_GENES = 50
N_PROBES = 80
N_MUTATIONS = 100

PATIENTS = [f"TCGA-{i:02d}-{j:04d}-01" for i in range(1, 5) for j in range(1, 6)]
GENES = [f"GENE_{i:03d}" for i in range(N_GENES)]
# Add known cancer genes
GENES = ["TP53", "BRCA1", "BRCA2", "PIK3CA", "ERBB2", "PTEN", "KRAS", "NRAS", "EGFR", "MYC"] + GENES
PROBES = [f"cg{i:08d}" for i in range(N_PROBES)]

# MC3 effect types (maps to our 17 columns)
EFFECT_TYPES = [
    "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins",
    "In_Frame_Del", "In_Frame_Ins", "Splice_Site", "Silent",
    "3'Flank", "3'UTR", "5'Flank", "5'UTR", "Intron", "RNA",
    "Nonstop_Mutation", "Translation_Start_Site"
]

# ============================================================
# A. RNA-Seq Wide TSV (genes x samples)
# ============================================================
rna_data = {f"TCGA-{i:02d}-{j:04d}-01": np.random.normal(10, 2, len(GENES)) 
            for i in range(1, 5) for j in range(1, 6)}
rna_df = pd.DataFrame(rna_data, index=GENES)
rna_df.index.name = "sample"
rna_df.to_csv("mock_rna.tsv", sep="\t")
print(f"Created mock_rna.tsv: {rna_df.shape}")

# ============================================================
# B. Methylation Wide TSV (probes x samples)
# ============================================================
meth_data = {f"TCGA-{i:02d}-{j:04d}-01": np.random.beta(2, 5, N_PROBES) 
             for i in range(1, 5) for j in range(1, 6)}
meth_df = pd.DataFrame(meth_data, index=PROBES)
meth_df.index.name = "sample"
meth_df.to_csv("mock_meth.tsv", sep="\t")
print(f"Created mock_meth.tsv: {meth_df.shape}")

# ============================================================
# C. Mutations Long TSV (MC3 format)
# ============================================================
mut_rows = []
for _ in range(N_MUTATIONS):
    patient = np.random.choice(PATIENTS)
    gene = np.random.choice(GENES)
    effect = np.random.choice(EFFECT_TYPES)
    mut_rows.append({
        "sample": patient,
        "chr": f"chr{np.random.randint(1, 23)}",
        "start": np.random.randint(1, 100000000),
        "end": np.random.randint(1, 100000000),
        "reference": np.random.choice(["A", "T", "C", "G"]),
        "alt": np.random.choice(["A", "T", "C", "G"]),
        "gene": gene,
        "effect": effect,
        "Amino_Acid_Change": f"p.X{np.random.randint(100,999)}Y",
        "DNA_VAF": round(np.random.uniform(0.05, 0.95), 2),
        "SIFT": np.random.choice(["deleterious", "tolerated", "."]),
        "PolyPhen": np.random.choice(["probably_damaging", "possibly_damaging", "benign", "."]),
    })
mut_df = pd.DataFrame(mut_rows)
mut_df.to_csv("mock_mut.tsv", sep="\t", index=False)
print(f"Created mock_mut.tsv: {mut_df.shape}")

# ============================================================
# D. Probe-to-Gene Map TSV
# ============================================================
# Map each probe to a random gene (multiple probes per gene)
probe_map_rows = []
for probe in PROBES:
    gene = np.random.choice(GENES)
    probe_map_rows.append({
        "id": probe,
        "gene": gene,
        "chrom": f"chr{np.random.randint(1, 23)}",
        "chromStart": np.random.randint(1, 100000000),
        "chromEnd": np.random.randint(1, 100000000),
        "strand": np.random.choice(["+", "-"])
    })
probe_map_df = pd.DataFrame(probe_map_rows)
probe_map_df.to_csv("mock_probe.tsv", sep="\t", index=False)
print(f"Created mock_probe.tsv: {probe_map_df.shape}")

print("\nAll mock files created!")
print("Run pipeline: python pipeline.py mock_rna.tsv mock_meth.tsv mock_mut.tsv mock_probe.tsv mock_features.csv")