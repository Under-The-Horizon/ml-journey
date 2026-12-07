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
    base_dir = Path(__file__).resolve().parent
    raw_dir = base_dir / "data" / "raw"
    customers = pd.read_csv(raw_dir / "customers.csv")
    orders = pd.read_csv(raw_dir / "orders.csv")
    profile_table("customers", customers)
    profile_table("orders", orders)

if __name__ == "__main__":
    main()