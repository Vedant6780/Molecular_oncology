"""
Stage 1: Load raw multi-omics data from three source files.
"""
import pandas as pd
from pathlib import Path


def load_rnaseq_wide(filepath: str | Path) -> pd.DataFrame:
    """
    Load RNA-Seq wide TSV (genes x samples).
    Returns long format: Patient_ID, Gene_Symbol, RNA_Expression
    """
    df = pd.read_csv(filepath, sep='\t')
    # First column is gene symbol (named 'sample' in header)
    gene_col = df.columns[0]
    patient_cols = df.columns[1:]
    
    # Melt to long format
    df_long = df.melt(
        id_vars=[gene_col],
        value_vars=patient_cols,
        var_name='Patient_ID',
        value_name='RNA_Expression'
    )
    df_long = df_long.rename(columns={gene_col: 'Gene_Symbol'})
    return df_long[['Patient_ID', 'Gene_Symbol', 'RNA_Expression']]


def load_methylation_wide(filepath: str | Path) -> pd.DataFrame:
    """
    Load DNA Methylation wide TSV (probes x samples).
    Returns long format: Patient_ID, Probe_ID, Methylation_Beta
    """
    df = pd.read_csv(filepath, sep='\t')
    probe_col = df.columns[0]
    patient_cols = df.columns[1:]
    
    df_long = df.melt(
        id_vars=[probe_col],
        value_vars=patient_cols,
        var_name='Patient_ID',
        value_name='Methylation_Beta'
    )
    df_long = df_long.rename(columns={probe_col: 'Probe_ID'})
    return df_long[['Patient_ID', 'Probe_ID', 'Methylation_Beta']]


def load_mutations_long(filepath: str | Path) -> pd.DataFrame:
    """
    Load somatic mutations long TSV.
    Returns: Patient_ID, Gene_Symbol, Variant_Classification
    """
    df = pd.read_csv(filepath, sep='\t')
    # Keep relevant columns
    df = df[['sample', 'gene', 'effect']].copy()
    df = df.rename(columns={
        'sample': 'Patient_ID',
        'gene': 'Gene_Symbol',
        'effect': 'Variant_Classification'
    })
    return df[['Patient_ID', 'Gene_Symbol', 'Variant_Classification']]


def load_probe_gene_map(filepath: str | Path) -> pd.DataFrame:
    """
    Load Illumina 450K probe-to-gene mapping.
    Returns: Probe_ID, Gene_Symbol
    """
    df = pd.read_csv(filepath, sep='\t')
    df = df[['id', 'gene']].copy()
    df = df.rename(columns={'id': 'Probe_ID', 'gene': 'Gene_Symbol'})
    return df.drop_duplicates()


if __name__ == '__main__':
    # Example usage with mock paths
    data_dir = Path('data')
    
    rna = load_rnaseq_wide(data_dir / 'rna_seq.tsv')
    meth = load_methylation_wide(data_dir / 'methylation.tsv')
    mut = load_mutations_long(data_dir / 'mutations.tsv')
    probe_map = load_probe_gene_map(data_dir / 'probe_gene_map.tsv')
    
    print('RNA shape:', rna.shape)
    print('Methylation shape:', meth.shape)
    print('Mutations shape:', mut.shape)
    print('Probe map shape:', probe_map.shape)
    print('\nRNA head:')
    print(rna.head())
    print('\nMethylation head:')
    print(meth.head())
    print('\nMutations head:')
    print(mut.head())
    print('\nProbe map head:')
    print(probe_map.head())