import numpy as np
import pandas as pd

CITY_ALIASES: dict[str, str] = {
    "Bombay": "Mumbai",
    "New Delhi": "Delhi",
    "Bangalore": "Bengaluru",
    "Madras": "Chennai",
    "Calcutta": "Kolkata",
}

CANONICAL_CITIES: set[str] = {
    "Pune",
    "Chennai",
    "Delhi",
    "Kolkata",
    "Bengaluru",
    "Mumbai",
    "Jaipur",
    "Hyderabad",
}

VALID_STATUSES: set[str] = {"delivered", "returned", "cancelled", "pending"}

DATE_FORMATS: tuple[str, ...] = ("%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y")

EMAIL_REGEX = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

def parse_dates(s: pd.Series, formats: tuple[str, ...] = DATE_FORMATS) -> pd.Series:
    """Parse mixed date formats explicitly; unparseable values become NaT."""
    cleaned = s.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[us]")
    for fmt in formats:
        parsed = pd.to_datetime(cleaned, format=fmt, errors="coerce")
        out = out.fillna(parsed)
    return out

def parse_amount(s: pd.Series) -> pd.Series:
    """Parse currency strings to float; values > 1,000,000 become NaN."""
    cleaned = (
        s.astype("string")
        .str.replace(r"(?i)rs\.?|inr|₹|,", "", regex=True)
        .str.strip()
    )
    nums = pd.to_numeric(cleaned, errors="coerce").astype("float64")
    return nums.mask(nums > 1_000_000, np.nan)

def clean_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the customers table."""
    out = df.copy()

    out["name"] = out["name"].astype("string").str.strip().str.title()

    email = out["email"].astype("string").str.strip().str.lower()
    out["email"] = email.where(email.str.match(EMAIL_REGEX, na=False), pd.NA)

    out["city"] = (
        out["city"]
        .astype("string")
        .str.strip()
        .str.title()
        .replace(CITY_ALIASES)
    )

    out["signup_date"] = parse_dates(out["signup_date"])

    age = pd.to_numeric(out["age"], errors="coerce")
    out["age"] = age.where(age.between(18, 100), np.nan)

    out["segment"] = out["segment"].astype("string").str.strip().str.title()

    out["customer_id"] = pd.to_numeric(out["customer_id"], errors="coerce").astype("Int64")

    out = out.drop_duplicates(subset=["customer_id"], keep="first").reset_index(drop=True)
    return out


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the orders table."""
    out = df.copy()

    out = out.drop_duplicates().reset_index(drop=True)

    out["status"] = (
        out["status"]
        .astype("string")
        .str.strip()
        .str.lower()
        .replace({"canceled": "cancelled"})
    )

    out["amount"] = parse_amount(out["amount"])
    out["order_date"] = parse_dates(out["order_date"])

    out["customer_id"] = pd.to_numeric(out["customer_id"], errors="coerce").astype("Int64")
    out["quantity"] = pd.to_numeric(out["quantity"], errors="coerce").astype("Int64")

    return out


def validate(customers: pd.DataFrame, orders: pd.DataFrame) -> None:
    """Validate cleaned tables; raise AssertionError with a clear message on failure."""
    assert customers["customer_id"].is_unique, "customer_id is not unique"
    assert orders["order_id"].is_unique, "order_id is not unique"

    bad_cities = set(customers["city"].dropna().unique()) - CANONICAL_CITIES
    assert not bad_cities, f"Unexpected cities found: {bad_cities}"

    valid_ages = customers["age"].dropna().between(18, 100).all()
    assert valid_ages, "Customer ages out of valid range [18, 100]"

    min_date, max_date = pd.Timestamp("2022-01-01"), pd.Timestamp("2025-06-30")
    for name, col in [("signup_date", customers["signup_date"]), ("order_date", orders["order_date"])]:
        in_range = col.dropna().between(min_date, max_date).all()
        assert in_range, f"{name} contains dates outside 2022-01-01 to 2025-06-30"

    assert (orders["amount"].dropna() > 0).all(), "Orders contain non-positive amounts"

    bad_statuses = set(orders["status"].dropna().unique()) - VALID_STATUSES
    assert not bad_statuses, f"Unexpected order statuses found: {bad_statuses}"