import pandas as pd


def exercise_easy() -> None:
    """Per-city summary with named aggregation, verifying size() vs count()."""
    orders = pd.DataFrame({
        "city": ["Pune", "Pune", "Delhi", "Delhi", "Delhi"],
        "amount": [100.0, 200.0, 50.0, None, 150.0],
        "status": ["delivered", "delivered", "returned", "delivered", "delivered"],
    })

    summary = orders.groupby("city").agg(
        orders=("amount", "size"),
        total_amount=("amount", "sum"),
        avg_amount=("amount", "mean"),
        non_missing_amounts=("amount", "count"),
    )

    # Delhi has 1 missing amount, so orders (3) != non_missing_amounts (2)
    assert summary.loc["Delhi", "orders"] == 3
    assert summary.loc["Delhi", "non_missing_amounts"] == 2
    assert summary.loc["Delhi", "total_amount"] == 200.0
    assert summary.loc["Delhi", "avg_amount"] == 100.0
    assert summary.loc["Pune", "orders"] == summary.loc["Pune", "non_missing_amounts"] == 2
    print("Easy passed:\n", summary, "\n")


def exercise_medium() -> None:
    """Fan-out detective: reproduce inflation, catch with validate=, then fix."""
    orders = pd.DataFrame({
        "order_id": [1, 2, 3],
        "cid": [10, 10, 20],
        "amount": [100.0, 200.0, 50.0],
    })
    cust_dup = pd.DataFrame({
        "cid": [10, 10, 20],  # duplicate key for cid 10
        "city": ["Pune", "Pune", "Delhi"],
    })

    # (a) Show row count and revenue inflating after a left merge
    bad_merge = orders.merge(cust_dup, on="cid", how="left")
    assert len(bad_merge) == 5  # inflated from 3
    assert bad_merge["amount"].sum() == 650.0  # inflated from 350.0

    # (b) Make validate= catch the duplicate key
    caught = False
    try:
        orders.merge(cust_dup, on="cid", how="left", validate="many_to_one")
    except pd.errors.MergeError:
        caught = True
    assert caught, "Expected pd.errors.MergeError for duplicate right keys"

    # (c) Fix by de-duplicating customers and verify row count & revenue
    cust_clean = cust_dup.drop_duplicates(subset=["cid"], keep="first")
    good_merge = orders.merge(cust_clean, on="cid", how="left", validate="many_to_one")
    assert len(good_merge) == len(orders) == 3
    assert good_merge["amount"].sum() == 350.0
    print("Medium passed: MergeError caught and fan-out fixed.\n")


def exercise_hard() -> None:
    """Days since previous order and per-customer amount rank (1 = largest)."""
    orders = pd.DataFrame({
        "customer_id": [1, 1, 1, 2, 2],
        "order_date": pd.to_datetime([
            "2024-01-10", "2024-01-01", "2024-01-15",
            "2024-02-01", "2024-02-05",
        ]),
        "amount": [300.0, 100.0, 200.0, 50.0, 150.0],
    })

    orders = orders.sort_values(["customer_id", "order_date"]).reset_index(drop=True)
    orders["days_since_prev"] = orders.groupby("customer_id")["order_date"].diff().dt.days
    orders["amount_rank"] = orders.groupby("customer_id")["amount"].rank(
        ascending=False, method="min"
    )

    # Verify customer 1 by hand:
    # 2024-01-01 (amt 100) -> prev: NaN, rank: 3
    # 2024-01-10 (amt 300) -> prev: 9,   rank: 1
    # 2024-01-15 (amt 200) -> prev: 5,   rank: 2
    c1 = orders[orders["customer_id"] == 1]
    assert pd.isna(c1["days_since_prev"].iloc[0])
    assert c1["days_since_prev"].iloc[1:].tolist() == [9.0, 5.0]
    assert c1["amount_rank"].tolist() == [3.0, 1.0, 2.0]
    print("Hard passed:\n", orders)


if __name__ == "__main__":
    exercise_easy()
    exercise_medium()
    exercise_hard()