"""
Full Stage 1→2 Pipeline: Raw files → 19-feature matrix.
"""
import pandas as pd
from pathlib import Path
from stage1_load import (
    load_rnaseq_wide,
    load_methylation_wide,
    load_mutations_long,
    load_probe_gene_map
)
from stage2_harmonize import run_stage2


def main(
    rna_path: str | Path,
    methylation_path: str | Path,
    mutation_path: str | Path,
    probe_map_path: str | Path,
    output_path: str | Path,
    scaler_path: str | Path = 'rna_scaler.pkl',
    fit_scaler: bool = True
):
    """
    Run complete Stage 1→2 pipeline.
    
    Args:
        rna_path: RNA-Seq wide TSV (genes x samples)
        methylation_path: Methylation wide TSV (probes x samples)
        mutation_path: Mutations long TSV (MC3 format)
        probe_map_path: Probe-to-gene map TSV
        output_path: Output CSV path for 19-feature matrix
        scaler_path: Path to save/load RNA StandardScaler
        fit_scaler: If True, fit new scaler; if False, load existing
    """
    print("=" * 60)
    print("STAGE 1: Loading raw data...")
    print("=" * 60)
    
    rna = load_rnaseq_wide(rna_path)
    print(f"RNA: {rna.shape[0]} rows, {rna['Patient_ID'].nunique()} patients, {rna['Gene_Symbol'].nunique()} genes")
    
    meth = load_methylation_wide(methylation_path)
    print(f"Methylation: {meth.shape[0]} rows, {meth['Patient_ID'].nunique()} patients, {meth['Probe_ID'].nunique()} probes")
    
    mut = load_mutations_long(mutation_path)
    print(f"Mutations: {mut.shape[0]} rows, {mut['Patient_ID'].nunique()} patients, {mut['Gene_Symbol'].nunique()} genes")
    
    probe_map = load_probe_gene_map(probe_map_path)
    print(f"Probe map: {probe_map.shape[0]} probe->gene mappings")
    
    print("\n" + "=" * 60)
    print("STAGE 2: Harmonizing & engineering features...")
    print("=" * 60)
    
    features = run_stage2(
        rna, meth, mut, probe_map,
        scaler_path=scaler_path,
        fit_scaler=fit_scaler
    )
    
    print(f"Output: {features.shape[0]} rows x {features.shape[1]} columns")
    print(f"Patients: {features['Patient_ID'].nunique()}")
    print(f"Genes: {features['Gene_Symbol'].nunique()}")
    print(f"Missing RNA: {features['RNA_Expression'].isna().sum()}")
    print(f"Missing Methylation: {features['Methylation_Beta'].isna().sum()}")
    
    # Save
    features.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")
    
    return features


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) == 6:
        _, rna_p, meth_p, mut_p, probe_p, out_p = sys.argv
        main(rna_p, meth_p, mut_p, probe_p, out_p)
    else:
        print("Usage: python pipeline.py <rna.tsv> <methylation.tsv> <mutations.tsv> <probe_map.tsv> <output.csv>")
        print("\nOr run demo with mock data:")
        print("  python create_mock_data.py")
        print("  python pipeline.py mock_rna.tsv mock_meth.tsv mock_mut.tsv mock_probe.tsv mock_features.csv")