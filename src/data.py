from pathlib import Path
import pandas as pd

from src.config import RAW_DATA_PATH

EXPECTED_COLUMNS = [
    "id",
    "chol",
    "stab.glu",
    "hdl",
    "ratio",
    "glyhb",
    "location",
    "age",
    "gender",
    "height",
    "weight",
    "frame",
    "bp.1s",
    "bp.1d",
    "bp.2s",
    "bp.2d",
    "waist",
    "hip",
    "time.ppn",
]


def load_raw_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw diabetes dataset from CSV."""
    return pd.read_csv(path)


def inspect_dataset(df: pd.DataFrame) -> dict:
    """Return basic structural metadata for a DataFrame."""
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "head": df.head(),
    }


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize null and zero values per column."""
    null_counts = df.isna().sum()
    zero_counts = (df == 0).sum()
    return pd.DataFrame(
        {
            "null_count": null_counts,
            "null_pct": (null_counts / len(df) * 100).round(2),
            "zero_count": zero_counts,
            "zero_pct": (zero_counts / len(df) * 100).round(2),
        }
    )


def validate_schema(df: pd.DataFrame) -> bool:
    """Verify that all expected columns are present in the dataset."""
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    return True
