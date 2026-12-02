# This script cleans the data, generates a screening subset, and prepares data for machine learning
import pandas as pd
import numpy as np
from IPython.display import display

# Machine learning imports
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def show_data_shape(clean_file, unclean_file):
    """Load the cleaned table if it already exists; otherwise load the raw file for inspection."""
    if pd.io.common.file_exists(clean_file):
        df_show = pd.read_csv(clean_file)
    else:
        df_show = pd.read_csv(unclean_file, sep=";", encoding="utf-8-sig")
        df_show.columns = [str(c).strip() for c in df_show.columns]

    print("Shape:", df_show.shape)
    print("Columns (", len(df_show.columns), "):", df_show.columns.tolist())
    display(df_show.head())


def change_bad_values(df):
    """Fix comma decimals and convert bad tokens/placeholders into NaN for numeric columns."""
    bad_tokens = {"", "na", "n/a", "nan", "null", "none", "#name?", "#value!", "?"}

    cat_or_binary_cols = {
        "Cycle(R/I)",
        "Weight gain(Y/N)",
        "hair growth(Y/N)",
        "Skin darkening (Y/N)",
        "PCOS (Y/N)",
    }

    for col in df.columns:
        if col not in cat_or_binary_cols:
            s = df[col].astype(str).str.strip()
            s = s.where(~s.str.lower().isin(bad_tokens), np.nan)
            s = s.str.replace(",", ".", regex=False)
            df[col] = pd.to_numeric(s, errors="coerce")

    return df

def recompute_missing_ratios(df):
    """Recompute BMI, Waist:Hip Ratio, and FSH/LH where missing."""
    if "BMI" in df.columns and "Weight (Kg)" in df.columns and "Height(Cm)" in df.columns:
        df["BMI"] = df["BMI"].fillna(df["Weight (Kg)"] / ((df["Height(Cm)"] / 100.0) ** 2))
    if "Waist:Hip Ratio" in df.columns and "Waist(inch)" in df.columns and "Hip(inch)" in df.columns:
        df["Waist:Hip Ratio"] = df["Waist:Hip Ratio"].fillna(
            df["Waist(inch)"] / df["Hip(inch)"].replace(0, np.nan)
        )
    if "FSH/LH" in df.columns and "FSH(mIU/mL)" in df.columns and "LH(mIU/mL)" in df.columns:
        df["FSH/LH"] = df["FSH/LH"].fillna(
            df["FSH(mIU/mL)"] / df["LH(mIU/mL)"].replace(0, np.nan)
        )
    return df


def remove_picked_columns(df, columns_to_drop):
    """Remove user-specified columns to drop (e.g., for the screening dataset)."""
    existing_drops = [c for c in columns_to_drop if c in df.columns]
    df_filtered = df.drop(columns=existing_drops)
    return df_filtered, existing_drops


def clean_data(input_file, output_cleaned, output_screening, columns_to_drop):
    # 1. Load raw semicolon-delimited CSV, clean column names, and drop unnamed artifacts
    df = pd.read_csv(input_file, sep=";", encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]

    # 2. Remove exact duplicate rows
    df = df.drop_duplicates().reset_index(drop=True)

    # 3. Clean bad tokens and fix comma decimals using change_bad_values()
    df = change_bad_values(df)

    # 4. Recompute BMI, Waist:Hip Ratio, and FSH/LH where missing
    df = recompute_missing_ratios(df)

    # 5. Fill remaining missing values with column median (or mode for non-numeric)
    for col in df.columns:
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                mode_val = df[col].mode()
                if not mode_val.empty:
                    df[col] = df[col].fillna(mode_val[0])

    # Save fully cleaned dataset
    df.to_csv(output_cleaned, index=False)
    print("Saved main cleaned dataset:", output_cleaned, "| Shape:", df.shape, "| Missing:", int(df.isna().sum().sum()))

    # 6. Create and save the screening subset using remove_picked_columns()
    df_clean = df.copy()
    df_screening, existing_drops = remove_picked_columns(df_clean, columns_to_drop)
    df_screening.to_csv(output_screening, index=False)

    print("\n--- Screening Dataset Summary ---")
    print("Original shape:", df_clean.shape)
    print("Dropped columns (", len(existing_drops), "):", existing_drops)
    print("Screening shape:", df_screening.shape)
    print("Kept columns (", len(df_screening.columns), "):", df_screening.columns.tolist())
    display(df_screening.head())

    return df, df_screening


def split_data(df_screening):
    """Load or retrieve the screening dataset, split into train/test, and scale features."""
    source_df = df_screening
    target = "PCOS (Y/N)"
    feature_cols = [c for c in source_df.columns if c != target]

    X = source_df[feature_cols].copy()
    y = source_df[target].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit scaler only on X_train to prevent leakage, then transform X_test
    prep = Pipeline([("scaler", StandardScaler())])
    X_tr = prep.fit_transform(X_train)
    X_te = prep.transform(X_test)

    print("Train shape:", X_train.shape, "| PCOS share:", round(float(y_train.mean()), 3))
    print("Test shape:", X_test.shape, "| PCOS share:", round(float(y_test.mean()), 3))

    return X_tr, X_te, y_train, y_test, prep