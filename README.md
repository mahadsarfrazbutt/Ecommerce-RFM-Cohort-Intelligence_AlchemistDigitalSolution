# E-Commerce RFM & Cohort Intelligence Dashboard

An interactive executive BI dashboard built with **Streamlit** for analyzing e-commerce transaction data—covering revenue quality, monthly customer retention cohorts, RFM customer segmentation, revenue leakage, and dataset auditing.

[![Live Dashboard](https://img.shields.io/badge/Streamlit_Cloud-Live_Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://ecommerce-rfm-cohort-intelligencealchemistdigitalsolution-a6qu.streamlit.app/)

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-3.0.3-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.5.1-013243?style=flat-square&logo=numpy&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-7.1.0-3F4F75?style=flat-square&logo=plotly&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.18.0-8CAAE6?style=flat-square&logo=scipy&logoColor=white)
![PyArrow](https://img.shields.io/badge/PyArrow-26.0.1-CC2927?style=flat-square&logo=apache&logoColor=white)

---

## Features

* **Executive Overview:** Net revenue, gross sales, return loss %, repeat customer rate, AOV, monthly revenue trend, top regions, and transaction quality breakdown.
* **Cohort Retention:** Monthly customer acquisition cohorts with a retention percentage heatmap.
* **RFM Customer Explorer:** Percentile-based R/F/M scoring, customer segment breakdown, filterable customer table, and one-click CSV export (including At-Risk VIP win-back audience).
* **Revenue Leakage & Insights:** Top returned products/regions, Pearson chi-square tests of independence (invoice outcome by region and return outcome by price quartile), and plain-language executive takeaways.
* **Dataset Audit:** Pre-filter data quality summary (duplicates, missing/invalid dates, negative quantities/prices, zero-value lines, missing values per column, and preview table).
* **Flexible Data Input:** Loads the default cleaned Parquet dataset or accepts a user-uploaded CSV with interactive column mapping.

---

## Executive Summary of Key Findings & Business Recommendations

### Key Analytical Findings
* **Dataset Coverage:** 1,033,031 cleaned transaction lines spanning **25 months** (`2009-12` through `2011-12`).
* **Customer Value Concentration:** Across **5,878 eligible unique customers** and **36,969 valid completed orders**, total net revenue is **\$17,374,804.27**. **Champions** alone generate **\$11,795,212.17** (**67.9%** of total net revenue).
* **Cancellation Leakage:** `C`-prefixed cancellation invoices account for **\$1,462,424.18** in order value (**\$58,496.97/month** average).
* **Ordinary Returns Data Caveat:** There are **3,393** ordinary return rows (**569,314 returned units**) on non-cancellation invoices, all recorded with a unit price of **\$0.00** in the source dataset—so returned quantities and return rates are more informative than recorded monetary reversals for those lines.
* **Price-Tier Return Pattern:** Return-event share is highest in the top unit-price quartile `(\$3.75, \$11,062.06]` (**0.102%**) compared to lower quartiles (**0.045%–0.061%**).

### Business Recommendations
1. **Protect & Retain Champions:** Since Champions contribute 67.9% of net revenue, prioritize VIP retention, loyalty benefits, and proactive account support for this segment.
2. **Target At-Risk VIPs for Win-Back:** Use the dashboard's **At-Risk VIP export** (`At-Risk / Slipping Away`, ≥ 2 completed orders, and monetary value ≥ 75th percentile) to launch targeted reactivation campaigns.
3. **Investigate Cancellations & High-Price Returns:** Audit operational causes behind `C`-prefixed cancellations (\$58.5k/month average) and inspect quality/fulfillment issues in the highest price quartile `(\$3.75, \$11,062.06]`.
4. **Fix Return Pricing Capture:** Update upstream transaction logging so non-cancellation returns retain their original unit price, enabling accurate monetary return-loss tracking.

---

## Methodology Overview

### RFM Scoring Rules
* **Eligible Purchases:** Non-cancellation (`InvoiceNo` not starting with `C`), valid `CustomerID`, `InvoiceNo`, and `InvoiceDate`, with `Quantity > 0` and `UnitPrice > 0`.
* **Metrics:**
  * **Recency (R):** Days since each customer's last purchase relative to `max(InvoiceDate).normalize() + 1 day` (lower is better; score is reversed).
  * **Frequency (F):** Distinct completed `InvoiceNo` count per customer.
  * **Monetary (M):** Sum of signed `_line_amount` (`Quantity × UnitPrice`) across non-cancellation revenue lines per customer.
* **Scoring:** Average percentile ranks mapped to a **1–5** scale using `ceil(percentile * 5)` clipped to `[1, 5]`.
* **Customer Segments:**
  * **Champions:** `R ≥ 4`, `F ≥ 4`, `M ≥ 4`
  * **At-Risk / Slipping Away:** `R ≤ 2` and (`F ≥ 4` or `M ≥ 4`)
  * **Potential Loyalists:** `R ≥ 4`, `F ≤ 3`, `M ≤ 4`
  * **Hibernating / Lost:** `R ≤ 2`, `F ≤ 2`, `M ≤ 2`
  * **Loyal Customers:** All remaining eligible customers

### Cohort Definitions
* **Acquisition Cohort (`CohortMonth`):** The month of each customer's first completed purchase within the selected filter window.
* **Activity Period (`Period`):** Number of months elapsed since acquisition (`ActivityMonth − CohortMonth`), excluding returns and cancellations.
* **Retention (%):** `Active customers in Period / CohortSize (Period 0) × 100`. Recent cohorts have fewer observable months; blank future cells indicate no observation exists yet rather than 0% retention.

### Statistical Tests (Pearson Chi-Square Test of Independence, $\alpha = 0.05$)

| Test | Variables | $\chi^2$ Statistic | df | p-value | Min Expected | Cells < 5 | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Test 1** | Invoice status vs. country | `522.264` | `22` | `1.65e-96` | `7.40` | `0.0%` | **Reject H₀** (associated; Cramér's V = `0.070`) |
| **Test 2** | Return status vs. unit-price quartile | `70.406` | `3` | `3.494e-15` | `114.13` | `0.0%` | **Reject H₀** (associated) |

*Note: Statistical association does not establish causation.*

---

## Project Structure

```text
.
├── app.py                           # Main Streamlit BI dashboard application
├── online_retail_II_clean.parquet   # Cleaned transaction dataset (Parquet, ~8.86 MB)
├── online_retail_II_clean.xlsx      # Cleaned transaction dataset (original Excel archive)
├── online_retail_II.xlsx            # Raw Online Retail II dataset
├── data_cleaning.ipynb              # Data cleaning and preparation notebook
├── rfm_segmentation.ipynb           # RFM scoring and customer segmentation notebook
├── revenue_leakage_audit.ipynb      # Revenue leakage and statistical analysis notebook
├── requirements.txt                 # Pinned Python dependencies for Streamlit Cloud
└── README.md                        # Project documentation
```

| File | Purpose |
| --- | --- |
| `app.py` | End-to-end interactive dashboard, caching, filtering, KPI/cohort/RFM/leakage analytics, and CSV export. |
| `online_retail_II_clean.parquet` | Production dataset loaded by `app.py` (1,033,031 rows, 11 columns, Snappy-compressed). |
| `online_retail_II_clean.xlsx` | Untouched cleaned Excel source kept for reference and reproducibility. |
| `online_retail_II.xlsx` | Original raw source dataset. |
| `data_cleaning.ipynb` | Exploratory cleaning and validation workflow producing the cleaned dataset. |
| `rfm_segmentation.ipynb` | Methodology development for percentile-based RFM scoring and customer segments. |
| `revenue_leakage_audit.ipynb` | Exploratory analysis of returns, cancellations, and chi-square hypothesis tests. |
| `requirements.txt` | Exact dependency versions required to deploy on Streamlit Cloud. |


---

## Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Author

**Mahad Sarfraz**
