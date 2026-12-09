import pandas as pd
import numpy as np
from pathlib import Path
import sys

def profile_table(name: str, df: pd.DataFrame) -> None:
    """Print the data quality profile for a dataframe>"""
    print(f"\n{'=' * 50}\nPROFILE: {name}\n{'=' * 50}")
    print(f"Shape: {df.shape}")
    print(f"Exact duplicates: {df.duplicated().sum()}")
    print("\nDtypes:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isna().sum())
    num_cols = df.select_dtypes(include="number").columns
    if len(num_cols) > 0:
        print("\nNumeric min / max:")
        print(df[num_cols].agg(["min", "max"]))
    cat_cols = df.select_dtypes(exclude="number").columns
    for col in cat_cols:
        print(f"\nValue counts for '{col}' (top 15, including NaN):")
        print(df[col].value_counts(dropna=False).head(15))



def main() -> None:
    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
    else:
        target = Path(__file__).resolve().parent / "data" / "raw"

    if target.is_file():
        df = pd.read_csv(target)
        profile_table(target.stem, df)
    elif target.is_dir():
        for csv_path in sorted(target.glob("*.csv")):
            profile_table(csv_path.stem, pd.read_csv(csv_path))
    else:
        print(f"Error: path not found: {target}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()