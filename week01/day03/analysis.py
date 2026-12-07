from typing import Any
import pandas as pd


def join_orders_customers(orders: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """Left-join orders to customers with many_to_one validation and merge indicator."""
    merged = orders.merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    assert len(merged) == len(orders), "Row count changed after left join!"
    return merged


def run_analysis(orders: pd.DataFrame, customers: pd.DataFrame) -> dict[str, Any]:
    """Compute join diagnostics and all 5 GroupBy summaries."""
    merged = join_orders_customers(orders, customers)

    matched = int((merged["_merge"] == "both").sum())
    no_id = int(merged["customer_id"].isna().sum())
    id_not_in_customers = int(((merged["_merge"] == "left_only") & merged["customer_id"].notna()).sum())

    # (a) Order count and total amount per status
    by_status = merged.groupby("status").agg(
        order_count=("order_id", "size"),
        total_amount=("amount", "sum"),
    )

    # (b) Delivered revenue per city, top 3
    delivered = merged[merged["status"] == "delivered"]
    top3_cities = (
        delivered.groupby("city")["amount"]
        .sum()
        .sort_values(ascending=False)
        .head(3)
    )

    # (c) Average order value per segment (including unknown segment)
    aov_by_segment = (
        merged.groupby("segment", dropna=False)["amount"]
        .mean()
        .rename("avg_order_value")
    )

    # (d) Monthly delivered revenue
    monthly_delivered = (
        delivered.assign(month=delivered["order_date"].dt.to_period("M"))
        .groupby("month")["amount"]
        .sum()
        .rename("delivered_revenue")
    )

    # (e) Share of each status within each city
    status_share_by_city = pd.crosstab(
        merged["city"], merged["status"], normalize="index"
    )

    return {
        "join_counts": {
            "both": matched,
            "left_only": no_id + id_not_in_customers,
            "no_customer_id": no_id,
            "id_not_in_customers": id_not_in_customers,
        },
        "by_status": by_status,
        "top3_cities": top3_cities,
        "aov_by_segment": aov_by_segment,
        "monthly_delivered": monthly_delivered,
        "status_share_by_city": status_share_by_city,
    }