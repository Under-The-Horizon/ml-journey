from pathlib import Path
import pandas as pd
import pytest

from analysis import run_analysis
from clean import clean_customers, clean_orders, validate
import make_messy_data

@pytest.fixture(scope="module")
def raw_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("raw")
    c, o, _ = make_messy_data.generate()
    c.to_csv(out / "customers.csv", index=False)
    o.to_csv(out / "orders.csv", index=False)
    return out

@pytest.fixture(scope="module")
def cleaned_data(raw_dir):
    customers = clean_customers(pd.read_csv(raw_dir / "customers.csv"))
    orders = clean_orders(pd.read_csv(raw_dir / "orders.csv"))
    validate(customers, orders)
    return customers, orders


def test_row_counts_and_uniqueness(cleaned_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    customers, orders = cleaned_data
    assert len(customers) == 500
    assert customers["customer_id"].is_unique
    assert len(orders) == 4000
    assert orders["order_id"].is_unique


def test_customer_acceptance_facts(cleaned_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    customers, _ = cleaned_data
    assert customers["email"].notna().sum() == 466
    assert customers["email"].isna().sum() == 34

    assert customers["signup_date"].isna().sum() == 23
    assert customers["age"].isna().sum() == 34
    assert customers["segment"].isna().sum() == 13

    assert customers["city"].value_counts().to_dict() == {
        "Pune": 78,
        "Chennai": 74,
        "Delhi": 70,
        "Kolkata": 63,
        "Bengaluru": 61,
        "Mumbai": 53,
        "Jaipur": 51,
        "Hyderabad": 50,
    }

    assert customers["segment"].value_counts().to_dict() == {
        "Consumer": 301,
        "Corporate": 97,
        "Home Office": 89,
    }


def test_order_acceptance_facts(cleaned_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    _, orders = cleaned_data
    assert orders["status"].value_counts().to_dict() == {
        "delivered": 3209,
        "returned": 310,
        "cancelled": 269,
        "pending": 212,
    }

    assert orders["order_date"].isna().sum() == 185
    assert orders["amount"].isna().sum() == 48
    assert orders["quantity"].isna().sum() == 80

    assert orders["order_date"].min() == pd.Timestamp("2022-01-14")
    assert orders["order_date"].max() == pd.Timestamp("2025-06-30")
    assert orders["amount"].median() == pytest.approx(1338.49, abs=0.01)


def test_join_and_revenue_facts(cleaned_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    customers, orders = cleaned_data
    results = run_analysis(orders, customers)

    assert results["join_counts"] == {
        "both": 3795,
        "left_only": 205,
        "no_customer_id": 89,
        "id_not_in_customers": 116,
    }

    delivered_total = results["by_status"].loc["delivered", "total_amount"]
    assert delivered_total == pytest.approx(5_693_969.98)

    top3 = results["top3_cities"]
    assert list(top3.index) == ["Pune", "Chennai", "Delhi"]
    assert delivered_total == pytest.approx(5_693_969.98, abs=0.01)
    assert top3["Pune"] == pytest.approx(874_794.66, abs=0.01)
    assert top3["Chennai"] == pytest.approx(850_532.68, abs=0.01)
    assert top3["Delhi"] == pytest.approx(786_944.90, abs=0.01)

def test_validate_rejects_unknown_city(cleaned_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    customers, orders = cleaned_data
    bad_customers = customers.copy()
    bad_customers.loc[bad_customers.index[0], "city"] = "Atlantis"
    with pytest.raises(AssertionError):
        validate(bad_customers, orders)


def test_validate_rejects_invalid_status(cleaned_data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    customers, orders = cleaned_data
    bad_orders = orders.copy()
    bad_orders.loc[bad_orders.index[0], "status"] = "lost_in_space"
    with pytest.raises(AssertionError):
        validate(customers, bad_orders)