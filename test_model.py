"""
End-to-end model testing script:
1. Processes raw mock input files through Stage 1 & Stage 2 preprocessing.
2. Aligns the 19-feature matrix to match the trained XGBoost model's expected schema.
3. Runs inference with balanced_xgboost_model.pkl and validates outputs.
4. Saves predictions to mock_predictions.csv and prints a test summary.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from stage1_load import (
    load_rnaseq_wide,
    load_methylation_wide,
    load_mutations_long,
    load_probe_gene_map,
)
from stage2_harmonize import run_stage2

CLASS_LABELS = {
    0: "Neutral",
    1: "Oncogene",
    2: "TSG",
    3: "Dual Role",
}


def build_feature_dataset(
    rna_path: str | Path,
    methylation_path: str | Path,
    mutation_path: str | Path,
    probe_map_path: str | Path,
    scaler_path: str | Path,
    features_out_path: str | Path | None = None,
) -> pd.DataFrame:
    """Process raw multi-omics TSV inputs into the 19-feature dataset using the saved scaler."""
    rna = load_rnaseq_wide(rna_path)
    meth = load_methylation_wide(methylation_path)
    mut = load_mutations_long(mutation_path)
    probe_map = load_probe_gene_map(probe_map_path)

    features_df = run_stage2(
        rna,
        meth,
        mut,
        probe_map,
        scaler_path=scaler_path,
        fit_scaler=False,
    )

    if features_out_path is not None:
        features_df.to_csv(features_out_path, index=False)

    return features_df


def align_features_for_model(features_df: pd.DataFrame, model) -> pd.DataFrame:
    """Select and reorder feature columns to match model.feature_names_in_."""
    if hasattr(model, "feature_names_in_"):
        expected_cols = list(model.feature_names_in_)
    else:
        expected_cols = model.get_booster().feature_names

    missing_cols = [col for col in expected_cols if col not in features_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required model feature columns: {missing_cols}")

    return features_df[expected_cols].copy()


def run_model_test(
    features_df: pd.DataFrame,
    model_path: str | Path,
    predictions_out_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load the trained XGBoost model, run inference, validate outputs, and return results."""
    model = joblib.load(model_path)
    X = align_features_for_model(features_df, model)

    preds = model.predict(X)
    probs = model.predict_proba(X)

    # Validate inference outputs
    n_rows = len(features_df)
    assert len(preds) == n_rows, f"Expected {n_rows} predictions, got {len(preds)}"
    assert probs.shape == (n_rows, len(CLASS_LABELS)), f"Unexpected prob shape: {probs.shape}"
    assert not np.isnan(probs).any(), "NaN values found in predicted probabilities"
    assert np.all((probs >= 0.0) & (probs <= 1.0)), "Probabilities outside [0, 1]"
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5), "Class probabilities do not sum to 1"
    assert set(np.unique(preds)).issubset(set(CLASS_LABELS.keys())), "Unexpected predicted class IDs"

    results = features_df[
        ["Patient_ID", "Gene_Symbol", "Methylation_Beta", "RNA_Expression", "Is_Mutated"]
    ].copy()
    results["Predicted_Class_ID"] = preds
    results["Predicted_Label"] = results["Predicted_Class_ID"].map(CLASS_LABELS)
    results["Prob_Neutral"] = probs[:, 0]
    results["Prob_Oncogene"] = probs[:, 1]
    results["Prob_TSG"] = probs[:, 2]
    results["Prob_Dual_Role"] = probs[:, 3]
    results["Max_Prob"] = probs.max(axis=1)
    results["Driver_Prob"] = 1.0 - results["Prob_Neutral"]

    if predictions_out_path is not None:
        results.to_csv(predictions_out_path, index=False)

    return results


def main():
    base_dir = Path(__file__).resolve().parent

    print("=" * 65)
    print("STEP 1: Processing raw mock input files into feature dataset...")
    print("=" * 65)
    features_df = build_feature_dataset(
        rna_path=base_dir / "mock_rna.tsv",
        methylation_path=base_dir / "mock_meth.tsv",
        mutation_path=base_dir / "mock_mut.tsv",
        probe_map_path=base_dir / "mock_probe.tsv",
        scaler_path=base_dir / "rna_scaler.pkl",
        features_out_path=base_dir / "mock_features.csv",
    )
    print(
        f"Dataset ready: {features_df.shape[0]} rows x {features_df.shape[1]} cols "
        f"({features_df['Patient_ID'].nunique()} patients, {features_df['Gene_Symbol'].nunique()} genes)"
    )
    print(f"Missing Methylation_Beta: {features_df['Methylation_Beta'].isna().sum()} rows")
    print(f"Mutated samples (Is_Mutated=1): {int(features_df['Is_Mutated'].sum())} rows")

    print("\n" + "=" * 65)
    print("STEP 2: Connecting balanced_xgboost_model.pkl & running test...")
    print("=" * 65)
    results = run_model_test(
        features_df=features_df,
        model_path=base_dir / "balanced_xgboost_model.pkl",
        predictions_out_path=base_dir / "mock_predictions.csv",
    )

    print("All inference sanity assertions PASSED.")
    print(f"Saved predictions to: {base_dir / 'mock_predictions.csv'}")

    print("\nPredicted Class Distribution:")
    counts = results["Predicted_Label"].value_counts()
    for class_id, label in CLASS_LABELS.items():
        cnt = int(counts.get(label, 0))
        pct = 100.0 * cnt / len(results)
        print(f"  Class {class_id} ({label:<9}): {cnt:4d} ({pct:5.2f}%)")

    print("\nTop 10 Highest-Confidence Non-Neutral Driver Predictions:")
    drivers = results[results["Predicted_Class_ID"] != 0].sort_values(
        by="Max_Prob", ascending=False
    )
    print(
        drivers[
            [
                "Patient_ID",
                "Gene_Symbol",
                "Predicted_Label",
                "Max_Prob",
                "Driver_Prob",
                "Is_Mutated",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
