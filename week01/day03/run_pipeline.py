import argparse
import json
from pathlib import Path
import pandas as pd

from analysis import run_analysis
from clean import clean_customers, clean_orders, validate


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, validate, and summarize orders data.")
    parser.add_argument("raw_dir", type=Path, help="Directory containing raw CSVs")
    parser.add_argument("clean_dir", type=Path, help="Directory to write cleaned CSVs and report.json")
    args = parser.parse_args()

    args.clean_dir.mkdir(parents=True, exist_ok=True)

    raw_customers = pd.read_csv(args.raw_dir / "customers.csv")
    raw_orders = pd.read_csv(args.raw_dir / "orders.csv")

    customers = clean_customers(raw_customers)
    orders = clean_orders(raw_orders)

    validate(customers, orders)
    results = run_analysis(orders, customers)

    customers.to_csv(args.clean_dir / "customers_clean.csv", index=False)
    orders.to_csv(args.clean_dir / "orders_clean.csv", index=False)

    report = {
        "customers_rows_raw": len(raw_customers),
        "customers_rows_clean": len(customers),
        "orders_rows_raw": len(raw_orders),
        "orders_rows_clean": len(orders),
        "join_counts": results["join_counts"],
    }
    (args.clean_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Pipeline succeeded. Report:")
    print(json.dumps(report, indent=2))
    print("\n(a) Orders & Total Amount per Status:\n", results["by_status"])
    print("\n(b) Top 3 Cities by Delivered Revenue:\n", results["top3_cities"])
    print("\n(c) Average Order Value per Segment:\n", results["aov_by_segment"])
    print("\n(d) Monthly Delivered Revenue (head):\n", results["monthly_delivered"].head())
    print("\n(e) Status Share within Each City:\n", results["status_share_by_city"].round(3))


if __name__ == "__main__":
    main()