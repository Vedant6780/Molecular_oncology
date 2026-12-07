"""
Stage 2: Harmonize identifiers & engineer 19-feature vectors.
Maps probes→genes, one-hot encodes mutations, merges modalities, scales RNA.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib

# 17 mutation one-hot columns (order matches FEATURE_SCHEMA)
MUTATION_COLUMNS = [
    "Mut_3'Flank",
    "Mut_3'UTR",
    "Mut_5'Flank",
    "Mut_5'UTR",
    "Mut_Frame_Shift_Del",
    "Mut_Frame_Shift_Ins",
    "Mut_In_Frame_Del",
    "Mut_In_Frame_Ins",
    "Mut_Intron",
    "Mut_Missense_Mutation",
    "Mut_Nonsense_Mutation",
    "Mut_Nonstop_Mutation",
    "Mut_RNA",
    "Mut_Silent",
    "Mut_Splice_Site",
    "Mut_Translation_Start_Site",
]

# Map MC3 effect names to our 17 columns
EFFECT_TO_COLUMN = {
    "3'Flank": "Mut_3'Flank",
    "3'UTR": "Mut_3'UTR",
    "5'Flank": "Mut_5'Flank",
    "5'UTR": "Mut_5'UTR",
    "Frame_Shift_Del": "Mut_Frame_Shift_Del",
    "Frame_Shift_Ins": "Mut_Frame_Shift_Ins",
    "In_Frame_Del": "Mut_In_Frame_Del",
    "In_Frame_Ins": "Mut_In_Frame_Ins",
    "Intron": "Mut_Intron",
    "Missense_Mutation": "Mut_Missense_Mutation",
    "Nonsense_Mutation": "Mut_Nonsense_Mutation",
    "Nonstop_Mutation": "Mut_Nonstop_Mutation",
    "RNA": "Mut_RNA",
    "Silent": "Mut_Silent",
    "Splice_Site": "Mut_Splice_Site",
    "Translation_Start_Site": "Mut_Translation_Start_Site",
}


def map_probes_to_genes(
    methylation_long: pd.DataFrame,
    probe_gene_map: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge methylation with probe→gene map, average beta per (Patient_ID, Gene_Symbol).
    Returns: Patient_ID, Gene_Symbol, Methylation_Beta
    """
    # Merge probes to genes
    meth_genes = methylation_long.merge(
        probe_gene_map,
        on='Probe_ID',
        how='inner'
    )
    # Average multiple probes per gene
    meth_agg = meth_genes.groupby(
        ['Patient_ID', 'Gene_Symbol'],
        as_index=False
    )['Methylation_Beta'].mean()
    return meth_agg


def one_hot_encode_mutations(mutations_long: pd.DataFrame) -> pd.DataFrame:
    """
    Convert long mutation table to one-hot 17 columns + Is_Mutated.
    Returns: Patient_ID, Gene_Symbol, Is_Mutated, Mut_3'Flank, ..., Mut_Translation_Start_Site
    """
    # Map effect to column name
    mutations_long = mutations_long.copy()
    mutations_long['Mut_Column'] = mutations_long['Variant_Classification'].map(EFFECT_TO_COLUMN)
    
    # Drop unmapped effects (e.g., 'Targeted_Region', 'IGR', etc.)
    mutations_long = mutations_long.dropna(subset=['Mut_Column'])
    
    # One-hot encode: each row becomes a 1 in its mutation column
    # Pivot to wide: (Patient_ID, Gene_Symbol) x 17 mutation columns
    mut_wide = mutations_long.pivot_table(
        index=['Patient_ID', 'Gene_Symbol'],
        columns='Mut_Column',
        values='Variant_Classification',
        aggfunc='count',  # count mutations per type
        fill_value=0
    ).reset_index()
    
    # Ensure all 17 columns exist
    for col in MUTATION_COLUMNS:
        if col not in mut_wide.columns:
            mut_wide[col] = 0
    
    # Convert counts to binary (any mutation of this type = 1)
    mut_wide[MUTATION_COLUMNS] = (mut_wide[MUTATION_COLUMNS] > 0).astype(int)
    
    # Is_Mutated = 1 if any of the 17 columns is 1
    mut_wide['Is_Mutated'] = (mut_wide[MUTATION_COLUMNS].sum(axis=1) > 0).astype(int)
    
    # Reorder columns
    cols = ['Patient_ID', 'Gene_Symbol', 'Is_Mutated'] + MUTATION_COLUMNS
    return mut_wide[cols]


def merge_modalities(
    rna_long: pd.DataFrame,
    methylation_gene: pd.DataFrame,
    mutations_wide: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge all three modalities on (Patient_ID, Gene_Symbol).
    Outer join to keep all genes from all modalities.
    """
    # Merge RNA + Methylation
    merged = rna_long.merge(
        methylation_gene,
        on=['Patient_ID', 'Gene_Symbol'],
        how='outer'
    )
    # Merge Mutations
    merged = merged.merge(
        mutations_wide,
        on=['Patient_ID', 'Gene_Symbol'],
        how='outer'
    )
    
    # Fill missing mutation columns with 0
    mut_cols = ['Is_Mutated'] + MUTATION_COLUMNS
    for col in mut_cols:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0).astype(int)
        else:
            merged[col] = 0
    
    # Fill missing RNA/Methylation with NaN (will be handled downstream)
    return merged


def scale_rna_expression(
    df: pd.DataFrame,
    scaler_path: str | Path | None = None,
    fit: bool = False
) -> tuple[pd.DataFrame, StandardScaler]:
    """
    Apply StandardScaler to RNA_Expression column.
    If fit=True, fit new scaler and save to scaler_path.
    If fit=False, load scaler from scaler_path.
    Returns (transformed_df, scaler).
    """
    df = df.copy()
    scaler = StandardScaler()
    
    # Only scale non-null values
    mask = df['RNA_Expression'].notna()
    
    if fit:
        # Fit on training data
        scaler.fit(df.loc[mask, ['RNA_Expression']])
        if scaler_path:
            joblib.dump(scaler, scaler_path)
    else:
        # Load existing scaler
        if scaler_path and Path(scaler_path).exists():
            scaler = joblib.load(scaler_path)
        else:
            raise ValueError("No scaler found. Provide scaler_path or set fit=True.")
    
    # Transform
    df.loc[mask, 'RNA_Expression'] = scaler.transform(df.loc[mask, ['RNA_Expression']])
    return df, scaler


def run_stage2(
    rna_long: pd.DataFrame,
    methylation_long: pd.DataFrame,
    mutations_long: pd.DataFrame,
    probe_gene_map: pd.DataFrame,
    scaler_path: str | Path | None = None,
    fit_scaler: bool = False
) -> pd.DataFrame:
    """
    Full Stage 2 pipeline.
    Returns DataFrame with 19 features + Patient_ID, Gene_Symbol.
    Column order: Patient_ID, Gene_Symbol, Methylation_Beta, RNA_Expression,
                  Is_Mutated, Mut_3'Flank, ..., Mut_Translation_Start_Site
    """
    # 1. Map probes to genes & average
    methylation_gene = map_probes_to_genes(methylation_long, probe_gene_map)
    
    # 2. One-hot encode mutations
    mutations_wide = one_hot_encode_mutations(mutations_long)
    
    # 3. Merge all modalities
    merged = merge_modalities(rna_long, methylation_gene, mutations_wide)
    
    # 4. Scale RNA expression
    merged, scaler = scale_rna_expression(merged, scaler_path, fit=fit_scaler)
    
    # 5. Ensure final column order
    final_cols = [
        'Patient_ID', 'Gene_Symbol',
        'Methylation_Beta', 'RNA_Expression',
        'Is_Mutated'
    ] + MUTATION_COLUMNS
    
    # Add any missing columns
    for col in final_cols:
        if col not in merged.columns:
            if col in ['Methylation_Beta', 'RNA_Expression']:
                merged[col] = np.nan
            else:
                merged[col] = 0
    
    return merged[final_cols]


if __name__ == '__main__':
    # Example usage (requires Stage 1 loaders)
    from stage1_load import (
        load_rnaseq_wide,
        load_methylation_wide,
        load_mutations_long,
        load_probe_gene_map
    )
    
    data_dir = Path('data')
    
    # Load raw data
    rna = load_rnaseq_wide(data_dir / 'rna_seq.tsv')
    meth = load_methylation_wide(data_dir / 'methylation.tsv')
    mut = load_mutations_long(data_dir / 'mutations.tsv')
    probe_map = load_probe_gene_map(data_dir / 'probe_gene_map.tsv')
    
    # Run Stage 2 (fit scaler on this data)
    features = run_stage2(rna, meth, mut, probe_map, scaler_path='rna_scaler.pkl', fit_scaler=True)
    
    print('Features shape:', features.shape)
    print('Columns:', list(features.columns))
    print('\nHead:')
    print(features.head(10))
    print('\nDtypes:')
    print(features.dtypes)
    print('\nMissing values:')
    print(features.isnull().sum())