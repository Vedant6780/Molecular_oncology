import joblib
import pandas as pd

FEATURE_SCHEMA = [
    "Methylation_Beta",
    "RNA_Expression",
    "Is_Mutated",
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

# Check scaler
scaler = joblib.load('rna_scaler.pkl')
print("Scaler mean:", scaler.mean_)
print("Scaler scale:", scaler.scale_)

# Verify output
df = pd.read_csv('mock_features.csv')
feature_cols = [c for c in df.columns if c not in ["Patient_ID", "Gene_Symbol"]]

print("\nFeature columns match schema:", feature_cols == FEATURE_SCHEMA)
print("Feature columns:", feature_cols)
print("\nSchema:", FEATURE_SCHEMA)