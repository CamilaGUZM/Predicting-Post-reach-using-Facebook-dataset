"""Loading, quality checks, variable selection and the chronological split."""
import numpy as np
import pandas as pd
from scipy import stats

from .config import DATA_DIR, DATA_FILE, FEATURES, TARGET


def load_data(path=DATA_FILE):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found. Put dataset_Facebook.csv in {path.parent}")
    return pd.read_csv(path, sep=";")


def check_data(df):
    """Print size, missing values, duplicates, logical rules and value ranges."""
    print(df.head())
    print(df.shape)
    df.info()
    print(df.isna().sum())
    print("Duplicated rows:", df.duplicated().sum())

    def share_ok(condition, mask=None):
        """Number of rows checked and number violating a logical rule."""
        mask = pd.Series(True, index=df.index) if mask is None else mask
        return pd.Series({"Rows checked": int(mask.sum()), "Violations": int((~condition & mask).sum())})

    complete_inter = df[["comment", "like", "share"]].notna().all(axis=1)
    consistency = pd.DataFrame({
        "Reach <= impressions": share_ok(df[TARGET] <= df["Lifetime Post Total Impressions"]),
        "Fan reach <= total reach": share_ok(df["Lifetime Post reach by people who like your Page"] <= df[TARGET]),
        "Fan impressions <= total impressions": share_ok(
            df["Lifetime Post Impressions by people who have liked your Page"] <= df["Lifetime Post Total Impressions"]),
        "Engaged users <= reach": share_ok(df["Lifetime Engaged Users"] <= df[TARGET]),
        "Interactions = comment + like + share": share_ok(
            df["Total Interactions"] == df[["comment", "like", "share"]].sum(axis=1), complete_inter),
    }).T
    print(consistency)

    print("Post Hour values:", sorted(df["Post Hour"].unique()))
    print("Weekday codes:   ", sorted(df["Post Weekday"].unique()))
    print("Type counts:     ", df["Type"].value_counts().to_dict())
    print("Category counts: ", df["Category"].value_counts().sort_index().to_dict())
    print("Paid counts:     ", df["Paid"].value_counts(dropna=False).to_dict())

    print(df.groupby("Post Month")["Page total likes"].agg(["count", "min", "max"]))
    print("Spearman correlation, month vs page likes:",
          round(stats.spearmanr(df["Post Month"], df["Page total likes"]).correlation, 3))


def split_by_month(df):
    """Return model data, train (Jan-Aug), validation (Sep-Oct), test (Nov-Dec) and period labels."""
    model_data = df[FEATURES + [TARGET]].copy()
    month = model_data["Post Month"]
    train = model_data[month <= 8].copy()
    validation = model_data[(month >= 9) & (month <= 10)].copy()
    test = model_data[month >= 11].copy()
    split = pd.Series(np.select([month <= 8, month <= 10], ["Train", "Validation"], "Test"),
                      index=model_data.index, name="Period")
    print("Training posts:", len(train))
    print("Validation posts:", len(validation))
    print("Test posts:", len(test))
    return model_data, train, validation, test, split


def save_splits(train, validation, test):
    train.to_csv(DATA_DIR / "train.csv", index=False)
    validation.to_csv(DATA_DIR / "validation.csv", index=False)
    test.to_csv(DATA_DIR / "test_reserved.csv", index=False)
