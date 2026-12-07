import numpy as np
import pandas as pd
import pytest

from clean import clean_customers, clean_orders, parse_amount, parse_dates


def test_amount_parsing() -> None:
    s = pd.Series(["₹1,299.50", "Rs. 1,299.50", "1,299.50 INR", "1299.5", "9999999.00"])
    result = parse_amount(s)
    assert result.iloc[:4].tolist() == [1299.5, 1299.5, 1299.5, 1299.5]
    assert pd.isna(result.iloc[4])


def test_date_parsing() -> None:
    s = pd.Series(["2024-04-03", "03/04/2024", "Apr 03, 2024", "0000-00-00", "unknown"])
    result = parse_dates(s)
    expected = pd.Timestamp("2024-04-03")
    assert all(result.iloc[i] == expected for i in range(3))
    assert pd.isna(result.iloc[3]) and pd.isna(result.iloc[4])


def test_city_normalization() -> None:
    df = pd.DataFrame({
        "customer_id": [1, 2],
        "name": ["a", "b"],
        "email": ["a@b.com", "b@b.com"],
        "city": [" bombay ", "NEW DELHI"],
        "signup_date": ["2024-01-01", "2024-01-01"],
        "age": [25, 30],
        "segment": ["consumer", "corporate"],
    })
    cleaned = clean_customers(df)
    assert cleaned["city"].tolist() == ["Mumbai", "Delhi"]


def test_status_normalization() -> None:
    df = pd.DataFrame({
        "order_id": [1, 2],
        "customer_id": [10, 11],
        "order_date": ["2024-01-01", "2024-01-02"],
        "amount": ["100", "200"],
        "quantity": [1, 2],
        "status": ["canceled", " CANCELLED "],
    })
    cleaned = clean_orders(df)
    assert cleaned["status"].tolist() == ["cancelled", "cancelled"]


def test_email_validation() -> None:
    df = pd.DataFrame({
        "customer_id": [1, 2],
        "name": ["a", "b"],
        "email": ["FOO@Example.com ", "foo@"],
        "city": ["Pune", "Pune"],
        "signup_date": ["2024-01-01", "2024-01-01"],
        "age": [25, 30],
        "segment": ["Consumer", "Consumer"],
    })
    cleaned = clean_customers(df)
    assert cleaned["email"].iloc[0] == "foo@example.com"
    assert pd.isna(cleaned["email"].iloc[1])


def test_age_bounds() -> None:
    df = pd.DataFrame({
        "customer_id": list(range(1, 8)),
        "name": ["a"] * 7,
        "email": ["a@b.com"] * 7,
        "city": ["Pune"] * 7,
        "signup_date": ["2024-01-01"] * 7,
        "age": [-1, 0, 17, 18, 100, 101, 999],
        "segment": ["Consumer"] * 7,
    })
    cleaned = clean_customers(df)
    assert cleaned["age"].isna().tolist() == [True, True, True, False, False, True, True]
    assert cleaned["age"].iloc[3] == 18
    assert cleaned["age"].iloc[4] == 100


def test_customer_deduplication() -> None:
    df = pd.DataFrame({
        "customer_id": [1, 1],
        "name": [" alice ", "ALICE"],
        "email": ["ALICE@example.com", "alice@example.com "],
        "city": [" bombay", "Mumbai "],
        "signup_date": ["2024-01-01", "01/01/2024"],
        "age": [30, 30],
        "segment": ["consumer", "CONSUMER"],
    })
    cleaned = clean_customers(df)
    assert len(cleaned) == 1
    assert cleaned["name"].iloc[0] == "Alice"


def test_purity() -> None:
    raw = pd.DataFrame({
        "customer_id": [1],
        "name": [" alice "],
        "email": ["ALICE@EXAMPLE.COM"],
        "city": ["bombay"],
        "signup_date": ["2024-01-01"],
        "age": [999],
        "segment": ["consumer"],
    })
    snapshot = raw.copy(deep=True)
    _ = clean_customers(raw)
    pd.testing.assert_frame_equal(raw, snapshot)