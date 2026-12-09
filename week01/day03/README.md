# Week 01, Day 03: E-Commerce Orders Data-Cleaning Pipeline

A reproducible pandas pipeline that profiles, cleans, validates, joins, and summarizes a messy Indian e-commerce dataset (`customers.csv` and `orders.csv`).

## Quickstart

```bash
# 1. Generate the seeded raw dataset (not committed to Git)
python make_messy_data.py data/raw

# 2. Profile the raw tables
python profile_data.py data/raw

# 3. Run the end-to-end cleaning, validation, and analysis pipeline
python run_pipeline.py data/raw data/clean

# 4. Run unit and acceptance tests
pytest -q
```

---

## 1. Defects Found Before Cleaning (Profiling)

Profiling the raw exports (`550` customer rows and `4,060` order rows) revealed **14 distinct data-quality defects**:

### Customers (`customers.csv`)
1. **Duplicate customer records:** 50 extra rows share an existing `customer_id` (often differing only in casing or whitespace).
2. **Inconsistent name formatting:** Leading/trailing whitespace and mixed casing (e.g., `" alice "`, `"ALICE"`).
3. **Malformed email addresses:** Entries missing a domain or TLD (e.g., `"foo@"`), plus uppercase letters and stray spaces.
4. **City aliases and casing:** Legacy or alternate spellings (`Bombay`, `New Delhi`, `Bangalore`, `Madras`, `Calcutta`) mixed with whitespace and inconsistent case.
5. **Mixed date formats in `signup_date`:** ISO (`2024-03-15`), day-first (`15/03/2024`), and month-name (`Mar 15, 2024`) formats in the same column.
6. **Unparseable/garbage dates:** Placeholder strings such as `"0000-00-00"` or `"unknown"`.
7. **Impossible ages:** Values outside the valid `[18, 100]` range (e.g., negative numbers, `0`, `17`, `101`, `999`).
8. **Inconsistent segment casing/whitespace:** Values like `"consumer"`, `" CONSUMER "` alongside missing values.

### Orders (`orders.csv`)
9. **Exact duplicate rows:** 60 exact duplicate order records (`4,060` raw rows vs. `4,000` unique orders).
10. **Inconsistent order status spellings:** Mixed casing, whitespace, and US vs. UK spelling (`"canceled"` vs. `"cancelled"`).
11. **Currency tokens and separators in `amount`:** Numeric values stored as strings with `₹`, `Rs.`, `INR`, and thousands commas (e.g., `"Rs. 1,299.50"`).
12. **Impossible order amounts:** Extreme sentinel/error values above `1,000,000` (e.g., `9999999.00`).
13. **Mixed and invalid `order_date` formats:** Same mixed formats and garbage date strings as `signup_date`.
14. **Broken and missing foreign keys:** Orders with missing `customer_id` (causing float upcasting on load) and orders referencing a `customer_id` that does not exist in `customers.csv`.

---

## 2. Cleaning Rules Implemented

All transformations are implemented as pure functions (`clean_customers`, `clean_orders`) in `clean.py` and verified by `validate()` before any output is written.

| Table | Column / Scope | Rule |
| :--- | :--- | :--- |
| **customers** | `name` | Strip whitespace, convert to title case. |
| | `email` | Strip whitespace, lowercase; set to missing if not matching `name@domain.tld`. |
| | `city` | Strip, title case, then map aliases: `Bombay → Mumbai`, `New Delhi → Delhi`, `Bangalore → Bengaluru`, `Madras → Chennai`, `Calcutta → Kolkata`. |
| | `signup_date` | Parse `%Y-%m-%d`, `%d/%m/%Y`, and `%b %d, %Y` explicitly; anything else becomes `NaT`. |
| | `age` | Keep values in `[18, 100]` inclusive; set anything else to missing (`NaN`). |
| | `segment` | Strip whitespace, title case; missing stays missing. |
| | *rows* | After cleaning all columns, keep one row per `customer_id` (`keep="first"`). |
| **orders** | *rows* | Drop exact duplicate rows first. |
| | `status` | Strip, lowercase, then map `"canceled" → "cancelled"`. |
| | `amount` | Strip currency tokens (`₹`, `Rs.`, `INR`, `,`) and parse to `float64`; set values `> 1,000,000` to `NaN`. |
| | `order_date` | Same explicit multi-format date parser as `signup_date`. |
| | `customer_id`, `quantity` | Cast to pandas nullable integer (`Int64`). |

---

## 3. Pipeline & Join Summary

- **Customers:** `550` raw rows → `500` clean unique rows (`466` valid emails, `34` missing).
- **Orders:** `4,060` raw rows → `4,000` clean unique rows (median amount: `1,338.49`; date range: `2022-01-14` to `2025-06-30`).
- **Left Join (`orders` → `customers`, `validate="many_to_one"`):**
  - Matched (`both`): **3,795**
  - Unmatched (`left_only`): **205** (`89` with no `customer_id`, `116` with a `customer_id` not present in `customers`)

---

## 4. Analysis Results

### (a) Order Count and Total Amount per Status
| Status | Order Count | Total Amount |
| :--- | :---: | :---: |
| `delivered` | 3,209 | 5,693,969.98 |
| `returned` | 310 | 577950.73 |
| `cancelled` | 269 | 528433.22 |
| `pending` | 212 | 373476.44 |

### (b) Top 3 Cities by Delivered Revenue (Known Customers)
1. **Pune:** `874,794.66`
2. **Chennai:** `850,532.68`
3. **Delhi:** `786,944.90`

### (c) Average Order Value per Segment (Including Unknown)
Consumer       1812.968775
Corporate      1827.581967
Home Office    1821.316167
<NA>           1788.415300
Name: avg_order_value, dtype: float64

### (d) Monthly Delivered Revenue
2022-01     4438.51
2022-02     5105.24
2022-03    12031.45
2022-04     1978.84
2022-05    23401.55
Freq: M, Name: delivered_revenue, dtype: float64

### (e) Share of Each Status Within Each City
 status     cancelled  delivered  pending  returned
city                                              
Bengaluru      0.058      0.797    0.051     0.094
Chennai        0.070      0.813    0.056     0.061
Delhi          0.067      0.802    0.051     0.080
Hyderabad      0.072      0.785    0.059     0.084
Jaipur         0.077      0.790    0.057     0.077
Kolkata        0.076      0.805    0.055     0.064
Mumbai         0.087      0.803    0.031     0.079
Pune           0.051      0.800    0.061     0.088
---

## 5. Key Decision Reflection: Set-to-Missing vs. Drop

Choosing to set impossible values—such as ages outside `[18, 100]` or order amounts above `1,000,000`—to missing (`NaN`) rather than dropping the entire row had a major impact on downstream accuracy. If we had dropped customers with invalid ages or missing emails, we would have broken the foreign-key link for their valid orders and artificially inflated the unmatched (`left_only`) count during the join. Similarly, dropping orders with an invalid amount or unparseable date would have distorted total order counts per status and biased the city-level status shares. By preserving the row and nullifying only the corrupted field, every valid column in that record remains available for aggregation while pandas reductions safely skip the `NaN` values. This approach also keeps missingness explicit so future ML models can treat it as a feature or impute it properly on the training split.