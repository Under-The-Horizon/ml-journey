"""Generate the messy raw data for Week 01 Day 03 (seeded, so everyone gets identical files).

Usage:
    python make_messy_data.py [out_dir]        # default out_dir: data/raw

Writes customers.csv and orders.csv. Do NOT read the defect logic below before you have
profiled the data yourself: discovering the mess is the point of the exercise.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7
N_CUSTOMERS = 500
N_ORDERS = 4000

FIRST = ["Aarav", "Vivaan", "Aditya", "Ishaan", "Diya", "Ananya", "Saanvi", "Kavya",
         "Rohan", "Arjun", "Meera", "Priya", "Neha", "Rahul", "Sneha", "Karan"]
LAST = ["Sharma", "Verma", "Gupta", "Singh", "Patel", "Reddy", "Iyer", "Nair",
        "Das", "Chopra", "Mehta", "Joshi", "Kulkarni", "Bose", "Khan", "Yadav"]
CITY_VARIANTS = {
    "Mumbai": ["Mumbai", "mumbai", " MUMBAI", "Bombay"],
    "Delhi": ["Delhi", "delhi", "New Delhi", "DELHI "],
    "Bengaluru": ["Bengaluru", "bengaluru", "Bangalore", "BANGALORE"],
    "Chennai": ["Chennai", "chennai", "Madras"],
    "Kolkata": ["Kolkata", "kolkata", "Calcutta"],
    "Hyderabad": ["Hyderabad", "hyderabad", "HYDERABAD "],
    "Pune": ["Pune", "pune", " PUNE"],
    "Jaipur": ["Jaipur", "jaipur", "JAIPUR"],
}
SEGMENT_VARIANTS = {
    "Consumer": ["Consumer", "consumer", " CONSUMER"],
    "Corporate": ["Corporate", "corporate", "CORPORATE "],
    "Home Office": ["Home Office", "home office", "HOME OFFICE"],
}
STATUS_VARIANTS = {
    "delivered": ["delivered", "Delivered", " DELIVERED"],
    "returned": ["returned", "Returned", "RETURNED "],
    "cancelled": ["cancelled", "Cancelled", "canceled", "CANCELLED "],
    "pending": ["pending", "Pending", "PENDING"],
}


def _fmt_date(rng: np.random.Generator, ts: pd.Timestamp) -> str:
    """Render a date in one of several formats, or as garbage."""
    r = rng.random()
    if r < 0.50:
        return ts.strftime("%Y-%m-%d")
    if r < 0.80:
        return ts.strftime("%d/%m/%Y")          # day first
    if r < 0.95:
        return ts.strftime("%b %d, %Y")
    return str(rng.choice(["N/A", "unknown", "0000-00-00"]))


def _jitter(rng: np.random.Generator, value):
    """Change case/whitespace only (keeps the information identical)."""
    if not isinstance(value, str):
        return value
    mode = rng.integers(0, 3)
    if mode == 0:
        return "  " + value + " "
    if mode == 1:
        return value.upper()
    return value.lower()


def generate() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rng = np.random.default_rng(SEED)

    # ------------------------------------------------------------------ customers
    ids = np.arange(1001, 1001 + N_CUSTOMERS)
    first = rng.choice(FIRST, N_CUSTOMERS)
    last = rng.choice(LAST, N_CUSTOMERS)
    names = np.array([f"{f} {l}" for f, l in zip(first, last)])
    emails_true = np.array([f"{f.lower()}.{l.lower()}{i % 100}@example.com" for f, l, i in zip(first, last, ids)])
    canon_city = rng.choice(list(CITY_VARIANTS), N_CUSTOMERS)
    canon_seg = rng.choice(list(SEGMENT_VARIANTS), N_CUSTOMERS, p=[0.6, 0.25, 0.15])
    signup = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 1095, N_CUSTOMERS), unit="D")
    age_true = rng.integers(18, 71, N_CUSTOMERS).astype(float)

    raw_name = np.array([_jitter(rng, n) if rng.random() < 0.3 else n for n in names], dtype=object)

    raw_email = emails_true.astype(object)
    for i in range(N_CUSTOMERS):
        r = rng.random()
        if r < 0.04:
            raw_email[i] = np.nan
        elif r < 0.07:
            raw_email[i] = rng.choice(["not_an_email", "foo@", "@bar.com", "john.doe.example.com"])
        elif r < 0.37:
            raw_email[i] = emails_true[i].upper()

    raw_city = np.array([rng.choice(CITY_VARIANTS[c]) for c in canon_city], dtype=object)
    raw_signup = np.array([_fmt_date(rng, d) for d in signup], dtype=object)

    raw_age = age_true.copy()
    for i in range(N_CUSTOMERS):
        r = rng.random()
        if r < 0.06:
            raw_age[i] = np.nan
        elif r < 0.08:
            raw_age[i] = rng.choice([-1.0, 0.0, 150.0, 999.0])

    raw_seg = np.array([rng.choice(SEGMENT_VARIANTS[s]) for s in canon_seg], dtype=object)
    for i in range(N_CUSTOMERS):
        if rng.random() < 0.03:
            raw_seg[i] = np.nan

    customers = pd.DataFrame({
        "customer_id": ids, "name": raw_name, "email": raw_email, "city": raw_city,
        "signup_date": raw_signup, "age": raw_age, "segment": raw_seg,
    })
    exact_dup = customers.sample(35, random_state=1)
    near_dup = customers.sample(15, random_state=2).copy()
    for col in ["name", "email", "city", "segment"]:
        near_dup[col] = [_jitter(rng, v) for v in near_dup[col]]
    customers_raw = pd.concat([customers, exact_dup, near_dup], ignore_index=True)
    customers_raw = customers_raw.sample(frac=1, random_state=3).reset_index(drop=True)

    # ------------------------------------------------------------------ orders
    oids = np.arange(5001, 5001 + N_ORDERS)
    cust_idx = rng.integers(0, N_CUSTOMERS, N_ORDERS)
    cid = ids[cust_idx].astype(float)
    r = rng.random(N_ORDERS)
    orphan = r < 0.03
    missing_cid = (r >= 0.03) & (r < 0.05)
    cid[orphan] = rng.integers(2001, 2061, orphan.sum())
    cid[missing_cid] = np.nan

    base = pd.to_datetime(signup[cust_idx])
    span = (np.datetime64("2025-06-30") - base.values.astype("datetime64[D]")).astype(int)
    offset = np.floor(rng.random(N_ORDERS) * np.minimum(900, span + 1)).astype(int)
    odate = pd.DatetimeIndex(base + pd.to_timedelta(offset, unit="D"))
    raw_odate = np.array([_fmt_date(rng, d) for d in odate], dtype=object)

    amount_true = np.clip(np.round(np.exp(rng.normal(7.2, 0.8, N_ORDERS)), 2), 50, 50000)
    raw_amount = np.empty(N_ORDERS, dtype=object)
    for i, a in enumerate(amount_true):
        f = rng.choice(4, p=[0.30, 0.25, 0.25, 0.20])
        raw_amount[i] = [f"{a:.2f}", f"₹{a:,.2f}", f"Rs. {a:,.2f}", f"{a:,.2f} INR"][f]
    amt_missing = rng.random(N_ORDERS) < 0.01
    raw_amount[amt_missing] = np.nan
    bad_idx = rng.choice(np.where(~amt_missing)[0], 6, replace=False)
    raw_amount[bad_idx] = "9999999.00"

    qty = rng.integers(1, 6, N_ORDERS).astype(float)
    qty[rng.random(N_ORDERS) < 0.02] = np.nan

    status_true = rng.choice(list(STATUS_VARIANTS), N_ORDERS, p=[0.80, 0.08, 0.07, 0.05])
    raw_status = np.array([rng.choice(STATUS_VARIANTS[s]) for s in status_true], dtype=object)

    orders = pd.DataFrame({
        "order_id": oids, "customer_id": cid, "order_date": raw_odate,
        "amount": raw_amount, "quantity": qty, "status": raw_status,
    })
    dup = orders.sample(60, random_state=4)
    orders_raw = pd.concat([orders, dup], ignore_index=True).sample(frac=1, random_state=5).reset_index(drop=True)

    truth = {
        "n_customers": N_CUSTOMERS, "n_orders": N_ORDERS,
        "orphan_orders": int(orphan.sum()), "missing_customer_orders": int(missing_cid.sum()),
        "amount_missing": int(amt_missing.sum()), "amount_invalid": 6,
        "delivered_revenue": float(np.round(amount_true[(status_true == "delivered") & ~amt_missing].sum()
                                            - amount_true[bad_idx][status_true[bad_idx] == "delivered"].sum(), 2)),
        "canon_city": dict(zip(ids, canon_city)),
    }
    return customers_raw, orders_raw, truth


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw")
    out.mkdir(parents=True, exist_ok=True)
    customers_raw, orders_raw, _ = generate()
    customers_raw.to_csv(out / "customers.csv", index=False)
    orders_raw.to_csv(out / "orders.csv", index=False)
    print(f"Wrote {len(customers_raw)} customer rows and {len(orders_raw)} order rows to {out}/")


if __name__ == "__main__":
    main()
