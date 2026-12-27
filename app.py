"""Interactive executive BI dashboard for e-commerce transaction data."""

# Application Configuration
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from scipy.stats import chi2_contingency
except ImportError:
    chi2_contingency = None

st.set_page_config(page_title="Commerce Intelligence | Executive BI", page_icon="📊", layout="wide")

# Shared visual defaults
NAVY = "#14283F"
TEAL = "#16A085"
BLUE = "#3977A8"
AMBER = "#E6A23C"
RED = "#D96C5F"
SEGMENT_ORDER = ["Champions", "Loyal Customers", "Potential Loyalists", "At-Risk / Slipping Away", "Hibernating / Lost"]
MONEY = "${:,.2f}"

st.markdown("""
<style>
.stApp { background: #F5F7FA; color: #172B4D; }
[data-testid="stSidebar"] { background: #14283F; }
[data-testid="stSidebar"] * { color: #F2F6FA !important; }
.hero { padding: 1.35rem 1.6rem; border-radius: 14px; color: white;
 background: linear-gradient(115deg, #14283F, #234C68); margin-bottom: 1rem; }
.hero h1 { margin: 0; font-size: 2rem; }
.hero p { color: #D6E4EE; margin: .35rem 0 0; }
[data-testid="stMetric"] { background: white; padding: 1rem 1.1rem; border-radius: 12px;
 border: 1px solid #E5EAF0; box-shadow: 0 2px 8px rgba(20,40,63,.04); }
.note { color: #617286; font-size: .88rem; }
</style>
""", unsafe_allow_html=True)

# Dataset Loading
@st.cache_data(show_spinner=False)
def load_existing_dataset(path_string: str, modified_time: float, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Load the cleaned Parquet dataset without changing its source file."""
    del modified_time  # The timestamp makes the cache refresh when the dataset changes.
    return pd.read_parquet(path_string, engine="pyarrow", columns=list(columns) if columns else None)


def find_default_dataset() -> pd.DataFrame | None:
    """Use an available workflow DataFrame or the cleaned Parquet file beside this app."""
    candidate = globals().get("retail_df_clean")
    if isinstance(candidate, pd.DataFrame):
        return candidate.copy(deep=True)
    parquet_file = Path(__file__).resolve().parent / "online_retail_II_clean.parquet"
    if parquet_file.exists():
        try:
            return load_existing_dataset(str(parquet_file), parquet_file.stat().st_mtime)
        except Exception as error:
            st.error(f"Could not load the cleaned dataset: {error}")
    return None


# CSV Upload and Column Mapping
FIELD_SPECS = {
    "invoice": ("Invoice / transaction ID", True), "customer": ("Customer ID", True),
    "date": ("Invoice / transaction date", True), "quantity": ("Quantity", True),
    "price": ("Unit price", True), "product": ("Product description / SKU", False),
    "country": ("Country / region", False), "category": ("Product category", False),
    "discount": ("Discount amount or rate", False), "return_status": ("Return status", False),
    "shipping": ("Shipping information", False),
}


def suggest_column(columns: list[str], field_key: str) -> str:
    """Suggest likely fields while keeping every mapping visible and editable."""
    aliases = {
        "invoice": ["invoiceno", "invoice", "transactionid", "orderid", "order"],
        "customer": ["customerid", "customer", "clientid"],
        "date": ["invoicedate", "date", "transactiondate", "orderdate"],
        "quantity": ["quantity", "qty", "units"], "price": ["unitprice", "price", "unitcost"],
        "product": ["description", "product", "sku", "productname"],
        "country": ["country", "region", "countryregion"], "category": ["category", "productcategory"],
        "discount": ["discount", "discountamount", "discountrate"],
        "return_status": ["returnstatus", "returned", "isreturn", "status"],
        "shipping": ["shipping", "shipregion", "shippingmethod"],
    }
    normalized = {"".join(ch for ch in str(col).lower() if ch.isalnum()): str(col) for col in columns}
    for alias in aliases[field_key]:
        if alias in normalized:
            return normalized[alias]
    for alias in aliases[field_key]:
        for key, original in normalized.items():
            if alias in key:
                return original
    return "(not mapped)"


def map_uploaded_columns(raw: pd.DataFrame) -> tuple[pd.DataFrame | None, dict[str, str]]:
    """Collect user-confirmed mappings and return standardized analytical fields."""
    options = ["(not mapped)"] + [str(column) for column in raw.columns]
    selected: dict[str, str] = {}
    st.sidebar.subheader("Map uploaded columns")
    for key, (label, required) in FIELD_SPECS.items():
        suggestion = suggest_column(list(raw.columns), key)
        index = options.index(suggestion) if suggestion in options else 0
        choice = st.sidebar.selectbox(label + (" *" if required else ""), options, index=index, key=f"mapping_{key}")
        if choice != "(not mapped)":
            selected[key] = choice
    missing = [FIELD_SPECS[key][0] for key, (_, required) in FIELD_SPECS.items() if required and key not in selected]
    if missing:
        st.sidebar.error("Map all required fields to continue: " + ", ".join(missing))
        return None, selected
    standard = pd.DataFrame(index=raw.index)
    for key, source_column in selected.items():
        standard[key] = raw[source_column]
    standard["_source_row"] = np.arange(len(raw))
    return standard, selected


# Data Validation and Auto-Audit
@st.cache_data(show_spinner=False)
def prepare_data(source: pd.DataFrame, already_standardized: bool = False) -> pd.DataFrame:
    """Create analytical fields on a copy; retain source rows for audit and review."""
    frame = source.copy(deep=False)
    if already_standardized:
        names = {"invoice":"InvoiceNo", "customer":"CustomerID", "date":"InvoiceDate", "quantity":"Quantity", "price":"UnitPrice", "product":"Description", "country":"Country", "category":"Category", "discount":"Discount", "return_status":"ReturnStatus", "shipping":"Shipping"}
        frame = frame.rename(columns={key: value for key, value in names.items() if key in frame})
    if "_source_row" not in frame:
        frame["_source_row"] = np.arange(len(frame))
    lookup = {"".join(ch for ch in str(c).lower() if ch.isalnum()): c for c in frame.columns}
    aliases = {
        "InvoiceNo":["invoice", "invoiceno", "transactionid", "orderid"], "CustomerID":["customerid", "customer", "clientid"],
        "InvoiceDate":["invoicedate", "date", "transactiondate", "orderdate"], "Quantity":["quantity", "qty", "units"],
        "UnitPrice":["unitprice", "price", "unitcost"], "Description":["description", "product", "productname", "sku"],
        "Country":["country", "region", "countryregion"], "Category":["category", "productcategory"],
        "Discount":["discount", "discountamount", "discountrate"], "ReturnStatus":["returnstatus", "returned", "isreturn"],
        "Shipping":["shipping", "shipregion", "shippingmethod"],
    }
    rename = {}
    for target, candidates in aliases.items():
        if target not in frame.columns:
            for candidate in candidates:
                if candidate in lookup:
                    rename[lookup[candidate]] = target
                    break
    frame = frame.rename(columns=rename)
    for column in ["InvoiceNo", "CustomerID", "Description", "Country", "Category", "ReturnStatus", "Shipping"]:
        if column in frame:
            frame[column] = frame[column].astype("string").str.strip().replace("", pd.NA)
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], errors="coerce") if "InvoiceDate" in frame else pd.NaT
    frame["Quantity"] = pd.to_numeric(frame["Quantity"], errors="coerce") if "Quantity" in frame else np.nan
    frame["UnitPrice"] = pd.to_numeric(frame["UnitPrice"], errors="coerce") if "UnitPrice" in frame else np.nan
    frame["_line_amount"] = frame["Quantity"] * frame["UnitPrice"]
    frame["_is_cancellation"] = frame["InvoiceNo"].astype("string").str.upper().str.startswith("C", na=False) if "InvoiceNo" in frame else False
    if "ReturnStatus" in frame:
        status = frame["ReturnStatus"].astype("string").str.lower().isin(["return", "returned", "yes", "true", "1"])
        frame["_is_return"] = frame["Quantity"].lt(0) | status
    else:
        frame["_is_return"] = frame["Quantity"].lt(0)
    invoice_ok = frame["InvoiceNo"].notna() if "InvoiceNo" in frame else pd.Series(False, index=frame.index)
    customer_ok = frame["CustomerID"].notna() if "CustomerID" in frame else pd.Series(False, index=frame.index)
    frame["_is_purchase"] = customer_ok & invoice_ok & frame["InvoiceDate"].notna() & ~frame["_is_cancellation"] & frame["Quantity"].gt(0) & frame["UnitPrice"].gt(0)
    frame["_is_revenue_line"] = invoice_ok & frame["InvoiceDate"].notna() & ~frame["_is_cancellation"] & frame["UnitPrice"].gt(0) & frame["Quantity"].ne(0)
    frame["_month"] = frame["InvoiceDate"].dt.to_period("M").dt.to_timestamp()
    return frame


def audit_dataset(raw: pd.DataFrame, data: pd.DataFrame) -> dict:
    """Summarize data quality, transaction signs, dates, and analysis readiness."""
    dates = data["InvoiceDate"].dropna()
    return {"rows":len(raw), "customers":data["CustomerID"].nunique() if "CustomerID" in data else 0,
        "transactions":data["InvoiceNo"].nunique() if "InvoiceNo" in data else 0, "duplicates":int(raw.duplicated().sum()),
        "invalid_dates":int(data["InvoiceDate"].isna().sum()), "negative_quantity":int(data["Quantity"].lt(0).sum()),
        "negative_price":int(data["UnitPrice"].lt(0).sum()), "zero_value":int(data["_line_amount"].fillna(0).eq(0).sum()),
        "date_min":dates.min() if len(dates) else pd.NaT, "date_max":dates.max() if len(dates) else pd.NaT,
        "missing_by_column":raw.isna().sum().sort_values(ascending=False), "countries":data["Country"].nunique() if "Country" in data else 0,
        "categories":data["Category"].nunique() if "Category" in data else 0, "purchase_rows":int(data["_is_purchase"].sum()),
        "return_rows":int((data["_is_return"] & ~data["_is_cancellation"]).sum()), "cancellation_rows":int(data["_is_cancellation"].sum())}


# Data Filtering
@st.cache_data(show_spinner=False)
def filter_frame(data: pd.DataFrame, start_date: date, end_date: date, countries: tuple, categories: tuple) -> pd.DataFrame:
    """Apply date and available dimension filters to prepared data."""
    mask = data["InvoiceDate"].dt.date.between(start_date, end_date)
    if countries and "Country" in data: mask &= data["Country"].isin(countries)
    if categories and "Category" in data: mask &= data["Category"].isin(categories)
    return data.loc[mask].copy()


# KPI Calculations
@st.cache_data(show_spinner=False)
def calculate_kpis(data: pd.DataFrame) -> dict:
    """Compute net sales, return loss, repeat rate, and completed-invoice AOV."""
    purchases = data.loc[data["_is_purchase"]]
    returns = data.loc[data["_is_revenue_line"] & data["_is_return"] & ~data["_is_cancellation"]]
    gross = float(purchases["_line_amount"].sum())
    returned = float(returns["_line_amount"].abs().sum())
    order_gross = purchases.groupby("InvoiceNo")["_line_amount"].sum()
    adjustments = returns.groupby("InvoiceNo")["_line_amount"].sum()
    # Invoice-linked returns adjust their original order. Unlinked returns remain
    # visible in net revenue but cannot be assigned to a particular completed order.
    order_values = order_gross.add(adjustments.reindex(order_gross.index).fillna(0))
    counts = purchases.groupby("CustomerID")["InvoiceNo"].nunique()
    return {"gross":gross, "returned":returned, "net":gross-returned,
        "return_loss_pct":returned/gross*100 if gross else 0.0, "customers":len(counts),
        "repeat_rate":float((counts > 1).mean()*100) if len(counts) else 0.0,
        "orders":int(purchases["InvoiceNo"].nunique()), "aov":float(order_values.sum()/len(order_values)) if len(order_values) else 0.0}


# Cohort Analysis
@st.cache_data(show_spinner=False)
def calculate_cohorts(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate monthly retention from each customer's first completed purchase."""
    purchases = data.loc[data["_is_purchase"], ["CustomerID", "InvoiceNo", "InvoiceDate"]].dropna().copy()
    if purchases.empty: return pd.DataFrame(), pd.DataFrame()
    purchases["CohortMonth"] = purchases.groupby("CustomerID")["InvoiceDate"].transform("min").dt.to_period("M")
    purchases["ActivityMonth"] = purchases["InvoiceDate"].dt.to_period("M")
    activity = purchases.groupby(["CohortMonth", "ActivityMonth"])["CustomerID"].nunique().reset_index(name="Customers")
    activity["Period"] = activity["ActivityMonth"].astype(int) - activity["CohortMonth"].astype(int)
    sizes = activity.loc[activity.Period.eq(0), ["CohortMonth", "Customers"]].rename(columns={"Customers":"CohortSize"})
    activity = activity.merge(sizes, on="CohortMonth", how="left")
    activity["Retention"] = activity["Customers"] / activity["CohortSize"] * 100
    return activity, activity.pivot(index="CohortMonth", columns="Period", values="Retention").sort_index()


# RFM Analysis
@st.cache_data(show_spinner=False)
def calculate_rfm(data: pd.DataFrame) -> pd.DataFrame:
    """Reuse project purchase rules, percentile scores, and customer segments."""
    purchases = data.loc[data["_is_purchase"]].copy()
    if purchases.empty: return pd.DataFrame()
    reference = purchases.InvoiceDate.max().normalize() + pd.Timedelta(days=1)
    metrics = purchases.groupby("CustomerID").agg(LastPurchaseDate=("InvoiceDate", "max"), Frequency=("InvoiceNo", "nunique"))
    revenue_lines = data.loc[data.InvoiceNo.notna() & data.InvoiceDate.notna() & ~data._is_cancellation & data.UnitPrice.gt(0) & data.CustomerID.notna()]
    revenue = revenue_lines.groupby("CustomerID")["_line_amount"].sum().rename("Monetary")
    metrics = metrics.join(revenue, how="left").fillna({"Monetary":0})
    metrics["Recency"] = (reference - metrics.LastPurchaseDate.dt.normalize()).dt.days

    def percentile_score(values: pd.Series, reverse: bool = False) -> pd.Series:
        percentile = values.rank(method="average", pct=True)
        if reverse: percentile = 1 - percentile + 1 / (2 * len(values))
        return np.ceil(percentile * 5).clip(1, 5).astype(int)

    metrics["R_Score"] = percentile_score(metrics.Recency, True)
    metrics["F_Score"] = percentile_score(metrics.Frequency)
    metrics["M_Score"] = percentile_score(metrics.Monetary)
    metrics["RFM_Score"] = metrics[["R_Score", "F_Score", "M_Score"]].sum(axis=1)
    metrics["RFM_Code"] = metrics.R_Score.astype(str) + metrics.F_Score.astype(str) + metrics.M_Score.astype(str)
    metrics["Customer_Segment"] = "Loyal Customers"
    metrics.loc[(metrics.R_Score >= 4) & (metrics.F_Score >= 4) & (metrics.M_Score >= 4), "Customer_Segment"] = "Champions"
    at_risk = (metrics.R_Score <= 2) & ((metrics.F_Score >= 4) | (metrics.M_Score >= 4))
    metrics.loc[at_risk, "Customer_Segment"] = "At-Risk / Slipping Away"
    potential = (metrics.R_Score >= 4) & (metrics.F_Score <= 3) & (metrics.M_Score <= 4)
    metrics.loc[potential, "Customer_Segment"] = "Potential Loyalists"
    hibernating = (metrics.R_Score <= 2) & (metrics.F_Score <= 2) & (metrics.M_Score <= 2)
    metrics.loc[hibernating, "Customer_Segment"] = "Hibernating / Lost"
    metrics.index.name = "CustomerID"
    return metrics.reset_index()


# Revenue Leakage and Statistical Analysis
def run_chi_square(table: pd.DataFrame) -> dict:
    """Run Pearson chi-square where at least two observed groups and outcomes exist."""
    table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
    if chi2_contingency is None: return {"ok":False, "reason":"Install scipy to calculate chi-square tests."}
    if table.shape[0] < 2 or table.shape[1] < 2: return {"ok":False, "reason":"At least two groups and outcomes are required."}
    try:
        statistic, p_value, dof, expected = chi2_contingency(table)
        return {"ok":True, "statistic":float(statistic), "p_value":float(p_value), "dof":int(dof), "min_expected":float(expected.min()), "small_expected_pct":float((expected < 5).mean()*100)}
    except Exception as error: return {"ok":False, "reason":str(error)}


def return_status_analysis(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Test invoice status association with region, pooling regions under 100 invoices."""
    if "Country" not in data: return pd.DataFrame(), {"ok":False, "reason":"Invoice IDs and region are needed for this test."}
    invoices = data.loc[data.InvoiceNo.notna()].groupby("InvoiceNo").agg(Country=("Country", "first"), IsCancellation=("_is_cancellation", "max"), HasReturn=("_is_return", "max")).reset_index()
    invoices["Status"] = np.select([invoices.IsCancellation, invoices.HasReturn], ["Cancellation", "Return"], default="Sale")
    invoices = invoices.dropna(subset=["Country"])
    if invoices.empty: return pd.DataFrame(), {"ok":False, "reason":"No invoices have a mapped region."}
    counts = invoices.Country.value_counts()
    invoices["RegionGroup"] = invoices.Country.where(~invoices.Country.isin(counts[counts < 100].index), "Other")
    table = pd.crosstab(invoices.Status, invoices.RegionGroup)
    return table, run_chi_square(table)


@st.cache_data(show_spinner=False)
def return_price_analysis(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compare return outcomes across positive-sale-price quartiles."""
    eligible = data.loc[data._is_revenue_line & ~data._is_cancellation].copy()
    prices = data.loc[data._is_purchase, "UnitPrice"].dropna()
    if eligible.empty or prices.nunique() < 2: return pd.DataFrame(), {"ok":False, "reason":"Not enough priced purchase and return observations."}
    try:
        _, bins = pd.qcut(prices, q=4, retbins=True, duplicates="drop")
        if len(bins) < 3: return pd.DataFrame(), {"ok":False, "reason":"Fewer than two distinct price brackets."}
        eligible["PriceBracket"] = pd.cut(eligible.UnitPrice, bins=bins, include_lowest=True)
        eligible["Outcome"] = np.where(eligible._is_return, "Return", "Non-return")
        eligible = eligible.dropna(subset=["PriceBracket"])
        summary = eligible.groupby("PriceBracket", observed=False).agg(Observations=("Outcome", "size"), Returns=("_is_return", "sum"), ReturnValue=("_line_amount", lambda values: float(values[values < 0].abs().sum()))).reset_index()
        summary["ReturnRate"] = np.where(summary.Observations > 0, summary.Returns / summary.Observations * 100, 0)
        return summary, run_chi_square(pd.crosstab(eligible.PriceBracket, eligible.Outcome))
    except Exception as error: return pd.DataFrame(), {"ok":False, "reason":str(error)}


def display_test(title: str, h0: str, h1: str, result: dict) -> None:
    """Present hypotheses, output, and limitations in plain language."""
    st.markdown(f"**{title}**")
    st.write(f"**H₀:** {h0}")
    st.write(f"**H₁:** {h1}")
    st.write("**Test:** Pearson chi-square test of independence · **Significance level:** 0.05")
    if not result.get("ok"):
        st.info("Test unavailable: " + result.get("reason", "Insufficient data."))
        return
    a, b, c = st.columns(3)
    a.metric("Test statistic", f"χ² = {result['statistic']:,.3f}")
    b.metric("P-value", f"{result['p_value']:.4g}")
    c.metric("Degrees of freedom", f"{result['dof']}")
    st.write("**Conclusion:** " + ("Evidence of an association in this dataset (reject H₀)." if result["p_value"] < .05 else "Insufficient evidence of an association (do not reject H₀)."))
    st.caption(f"Minimum expected cell count {result['min_expected']:.2f}; {result['small_expected_pct']:.1f}% of expected cells are below 5. Association does not prove cause; significance does not measure business impact.")


# Dashboard Visualization Helpers
def style_plot(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply shared chart styling and readable margins."""
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=18, r=18, t=50, b=18), font=dict(family="Arial, sans-serif", color=NAVY), legend_title_text="")
    return fig


# CSV Export Functionality
def customer_csv(frame: pd.DataFrame) -> bytes:
    """Encode a target customer table in spreadsheet-friendly CSV format."""
    return frame.to_csv(index=False).encode("utf-8-sig")


# Main Application Execution
st.markdown('<div class="hero"><h1>Commerce Intelligence</h1><p>Executive view of revenue quality, customer retention, and growth opportunities.</p></div>', unsafe_allow_html=True)
st.sidebar.title("Workspace")
mode = st.sidebar.radio("Dataset", ["Existing cleaned dataset", "Upload a transaction CSV"], index=0)
standard_upload = False
mapping = {}
if mode == "Existing cleaned dataset":
    raw_data = find_default_dataset()
    if raw_data is None:
        st.error("Cleaned dataset not found. Place online_retail_II_clean.parquet beside app.py or upload a CSV.")
        st.stop()
else:
    uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV to begin. Analysis starts after required fields are mapped.")
        st.stop()
    try:
        raw_upload = pd.read_csv(uploaded, low_memory=False)
    except Exception as error:
        st.error(f"Could not read CSV: {error}")
        st.stop()
    raw_data, mapping = map_uploaded_columns(raw_upload)
    if raw_data is None: st.stop()
    raw_data = raw_data.copy()
    raw_data["_original_row"] = np.arange(len(raw_data))
    standard_upload = True

prepared = prepare_data(raw_data, already_standardized=standard_upload)
report = audit_dataset(raw_data, prepared)
if report["purchase_rows"] == 0: st.warning("No qualifying completed purchase rows were found. Review mappings, quantities, prices, and cancellation IDs.")

# Global filters
st.sidebar.divider()
st.sidebar.subheader("Global filters")
valid_dates = prepared.InvoiceDate.dropna()
if valid_dates.empty:
    st.error("No valid dates are available. Check the date mapping and source format.")
    st.stop()
minimum_date, maximum_date = valid_dates.min().date(), valid_dates.max().date()
date_pick = st.sidebar.date_input("Invoice date range", value=(minimum_date, maximum_date), min_value=minimum_date, max_value=maximum_date)
if isinstance(date_pick, tuple) and len(date_pick) == 2: start_date, end_date = date_pick
else: start_date = end_date = date_pick
countries = sorted(prepared.Country.dropna().astype(str).unique()) if "Country" in prepared else []
categories = sorted(prepared.Category.dropna().astype(str).unique()) if "Category" in prepared else []
selected_countries = st.sidebar.multiselect("Country / region", countries, default=countries if len(countries) <= 12 else [], disabled=not countries)
selected_categories = st.sidebar.multiselect("Product category", categories, default=categories, disabled=not categories)
if not countries: st.sidebar.caption("No region field mapped.")
if not categories: st.sidebar.caption("No category field mapped.")
filtered = filter_frame(prepared, start_date, end_date, tuple(selected_countries), tuple(selected_categories))
kpis = calculate_kpis(filtered)

# Dashboard Navigation
overview_tab, cohort_tab, rfm_tab, leakage_tab, audit_tab = st.tabs(["Executive Overview", "Cohort Retention", "RFM Customer Explorer", "Revenue Leakage & Insights", "Dataset Audit"])

with overview_tab:
    st.subheader("Performance snapshot")
    st.caption(f"Filtered period: {start_date:%d %b %Y} – {end_date:%d %b %Y} · {len(filtered):,} transaction lines")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Net revenue", MONEY.format(kpis["net"]), help="Qualifying positive sales less negative-quantity returns; cancellation invoices are excluded.")
    k2.metric("Return loss", f"{kpis['return_loss_pct']:.1f}%", help=f"Absolute ordinary return value ÷ gross qualifying sales ({MONEY.format(kpis['gross'])}).")
    k3.metric("Repeat customer rate", f"{kpis['repeat_rate']:.1f}%", help="Customers with more than one distinct completed invoice divided by customers with a completed purchase.")
    k4.metric("Average order value", MONEY.format(kpis["aov"]), help="Net invoice value divided by distinct invoices with a completed purchase; invoice-linked returns are subtracted.")
    a, b, c = st.columns(3)
    a.metric("Gross sales", MONEY.format(kpis["gross"]))
    b.metric("Return value", MONEY.format(kpis["returned"]))
    c.metric("Completed orders", f"{kpis['orders']:,}")
    st.markdown('<p class="note">C-prefixed invoices are cancellations and excluded. Negative quantity lines on other invoices reduce net revenue. Positive-quantity returns require a mapped return-status field.</p>', unsafe_allow_html=True)
    monthly = filtered.loc[filtered._is_purchase].groupby("_month").agg(GrossSales=("_line_amount", "sum"), Orders=("InvoiceNo", "nunique")).reset_index()
    monthly_returns = filtered.loc[filtered._is_revenue_line & filtered._is_return & ~filtered._is_cancellation].groupby("_month")["_line_amount"].sum().abs()
    if not monthly.empty:
        monthly["ReturnValue"] = monthly._month.map(monthly_returns).fillna(0)
        monthly["NetRevenue"] = monthly.GrossSales - monthly.ReturnValue
        fig = px.line(monthly, x="_month", y=["GrossSales", "NetRevenue"], markers=True, title="Monthly gross sales and net revenue", labels={"_month":"Month", "value":"Revenue", "variable":"Measure"}, color_discrete_sequence=[BLUE, TEAL])
        st.plotly_chart(style_plot(fig), use_container_width=True)
    left, right = st.columns(2)
    if "Country" in filtered:
        geo = filtered.loc[filtered._is_purchase].groupby("Country", as_index=False)["_line_amount"].sum().sort_values("_line_amount", ascending=False).head(10)
        with left:
            st.markdown("**Top regions by gross sales**")
            if not geo.empty:
                fig = px.bar(geo.sort_values("_line_amount"), x="_line_amount", y="Country", orientation="h", labels={"_line_amount":"Gross sales"}, color_discrete_sequence=[BLUE])
                st.plotly_chart(style_plot(fig, 330), use_container_width=True)
            else: st.info("No region sales in this filter.")
    with right:
        st.markdown("**Transaction quality**")
        quality = pd.DataFrame({"Measure":["Qualifying sale rows", "Return rows", "Cancellation rows"], "Rows":[int(filtered._is_purchase.sum()), int((filtered._is_return & ~filtered._is_cancellation).sum()), int(filtered._is_cancellation.sum())]})
        fig = px.bar(quality, x="Measure", y="Rows", color="Measure", color_discrete_sequence=[BLUE, AMBER, RED])
        st.plotly_chart(style_plot(fig, 330), use_container_width=True)

with cohort_tab:
    st.subheader("Monthly customer retention")
    st.caption("Acquisition month is each customer's first completed purchase within the selected window. Returns and cancellations do not create activity.")
    _, cohort_matrix = calculate_cohorts(filtered)
    if cohort_matrix.empty: st.info("No completed purchases are available for cohort analysis.")
    else:
        values = cohort_matrix.to_numpy(dtype=float)
        cell_text = np.empty(values.shape, dtype=object)
        for row in range(values.shape[0]):
            for column in range(values.shape[1]): cell_text[row, column] = f"{values[row, column]:.0f}%" if np.isfinite(values[row, column]) else ""
        fig = go.Figure(data=go.Heatmap(z=values, x=[f"Month {c}" for c in cohort_matrix.columns], y=cohort_matrix.index.astype(str), text=cell_text, texttemplate="%{text}", colorscale=[[0,"#F1F5F8"],[.5,"#72B7A3"],[1,"#116B66"]], zmin=0, zmax=100, colorbar=dict(title="Retained %"), hovertemplate="Cohort %{y}<br>%{x}<br>Retention %{z:.1f}%<extra></extra>"))
        fig.update_yaxes(autorange="reversed", title="Acquisition cohort")
        fig.update_xaxes(title="Months since acquisition")
        st.plotly_chart(style_plot(fig, max(420, min(800, 32*len(cohort_matrix)))), use_container_width=True)
        st.caption("Recent cohorts have fewer observable months. Blank future cells mean no observation exists yet, not zero retention.")

with rfm_tab:
    st.subheader("Customer value and engagement")
    rfm = calculate_rfm(filtered)
    if rfm.empty: st.info("RFM requires qualifying customer purchases in the selected filters.")
    else:
        segment_summary = rfm.groupby("Customer_Segment").agg(Customers=("CustomerID", "nunique"), NetMonetary=("Monetary", "sum")).reset_index()
        segment_summary["Customer_Segment"] = pd.Categorical(segment_summary.Customer_Segment, categories=SEGMENT_ORDER, ordered=True)
        segment_summary = segment_summary.sort_values("Customer_Segment")
        left, right = st.columns(2)
        with left:
            fig = px.bar(segment_summary, x="Customer_Segment", y="Customers", color="Customer_Segment", color_discrete_sequence=px.colors.qualitative.Safe, title="Customers by RFM segment")
            st.plotly_chart(style_plot(fig, 350), use_container_width=True)
        with right:
            fig = px.bar(segment_summary, x="Customer_Segment", y="NetMonetary", color="Customer_Segment", color_discrete_sequence=px.colors.qualitative.Safe, title="Net monetary value by segment", labels={"NetMonetary":"Net value"})
            st.plotly_chart(style_plot(fig, 350), use_container_width=True)
        choices = ["All segments"] + [segment for segment in SEGMENT_ORDER if segment in set(rfm.Customer_Segment)]
        segment_choice = st.selectbox("Explore customer segment", choices)
        cols = ["CustomerID", "Recency", "Frequency", "Monetary", "R_Score", "F_Score", "M_Score", "RFM_Score", "RFM_Code", "Customer_Segment"]
        shown = rfm if segment_choice == "All segments" else rfm.loc[rfm.Customer_Segment == segment_choice]
        shown = shown[cols].sort_values(["Monetary", "Recency"], ascending=[False, True])
        st.dataframe(shown, use_container_width=True, hide_index=True, column_config={"Monetary":st.column_config.NumberColumn(format="$%.2f"), "Recency":st.column_config.NumberColumn(format="%d days")})
        st.download_button("Download selected customer list", customer_csv(shown), "rfm_customers.csv", "text/csv")
        st.markdown("**Quick action · win-back**")
        threshold = float(rfm.Monetary.quantile(.75))
        st.caption(f"VIP rule: At-Risk / Slipping Away, at least 2 completed invoices, and monetary value at or above the eligible customer 75th percentile ({MONEY.format(threshold)}).")
        vip = rfm.loc[(rfm.Customer_Segment == "At-Risk / Slipping Away") & (rfm.Frequency >= 2) & (rfm.Monetary >= threshold), cols]
        st.metric("At-risk VIP audience", f"{len(vip):,} customers")
        st.download_button("Export At-Risk VIP Customers for Win-Back Campaign", customer_csv(vip), "at_risk_vip_winback.csv", "text/csv", disabled=vip.empty)
        if vip.empty: st.info("No customers meet all three rules in this filter.")
        st.caption("RFM uses average percentile ranks, five score levels, and the project notebook segments. Monetary includes signed return adjustments when customer IDs are available.")

with leakage_tab:
    st.subheader("Revenue leakage and statistical insights")
    a, b, c = st.columns(3)
    a.metric("Gross qualifying sales", MONEY.format(kpis["gross"]))
    b.metric("Observed return reversals", MONEY.format(kpis["returned"]))
    c.metric("Net revenue", MONEY.format(kpis["net"]))
    st.caption("Cancellation value is not counted as previously earned revenue. These are revenue amounts, not profit; costs and margins are unavailable.")
    negative = filtered.loc[filtered._is_return & ~filtered._is_cancellation].copy()
    if not negative.empty:
        negative["ReturnValue"] = negative._line_amount.abs()
        left, right = st.columns(2)
        if "Description" in negative:
            products = negative.groupby("Description", as_index=False).ReturnValue.sum().sort_values("ReturnValue", ascending=False).head(10)
            with left:
                st.markdown("**Products with highest observed return value**")
                fig = px.bar(products.sort_values("ReturnValue"), x="ReturnValue", y="Description", orientation="h", labels={"ReturnValue":"Return value"}, color_discrete_sequence=[RED])
                st.plotly_chart(style_plot(fig, 380), use_container_width=True)
        if "Country" in negative:
            regions = negative.groupby("Country", as_index=False).ReturnValue.sum().sort_values("ReturnValue", ascending=False).head(10)
            with right:
                st.markdown("**Regions with highest observed return value**")
                fig = px.bar(regions.sort_values("ReturnValue"), x="ReturnValue", y="Country", orientation="h", labels={"ReturnValue":"Return value"}, color_discrete_sequence=[AMBER])
                st.plotly_chart(style_plot(fig, 380), use_container_width=True)
    else: st.info("No ordinary return lines appear within these filters.")
    if "Discount" in filtered:
        st.markdown("**Discount field detected**")
        st.write("Discount values are available, but their unit (rate or amount) is not assumed. Confirm the field definition before interpreting it.")
    else: st.info("Discount analysis unavailable: no discount column was mapped.")
    st.markdown("**Statistical tests**")
    status_table, status_result = return_status_analysis(filtered)
    display_test("Test 1 · invoice outcome by region", "Invoice outcome (sale, return, cancellation) is independent of region.", "Invoice outcome is associated with region.", status_result)
    if not status_table.empty:
        with st.expander("View invoice outcome contingency table"): st.dataframe(status_table, use_container_width=True)
    price_summary, price_result = return_price_analysis(filtered)
    display_test("Test 2 · return outcome across price brackets", "Return outcome is independent of positive-sale price bracket.", "Return outcome is associated with positive-sale price bracket.", price_result)
    if not price_summary.empty:
        chart_summary = price_summary.copy()
        chart_summary["PriceBracketLabel"] = chart_summary["PriceBracket"].map(str)
        fig = px.bar(chart_summary, x="PriceBracketLabel", y="ReturnRate", hover_data=["Returns", "Observations", "ReturnValue"], labels={"PriceBracketLabel":"Unit-price bracket", "ReturnRate":"Return observations (%)"}, title="Observed return-line share by positive sale-price quartile", color_discrete_sequence=[TEAL])
        st.plotly_chart(style_plot(fig, 350), use_container_width=True)
    st.markdown("**Executive takeaways**")
    if kpis["orders"]: st.write(f"• The selected period contains **{kpis['orders']:,} completed orders**; **{kpis['repeat_rate']:.1f}%** of purchasing customers ordered more than once.")
    if kpis["returned"] > 0:
        st.write(f"• Observed return value is **{MONEY.format(kpis['returned'])}** ({kpis['return_loss_pct']:.1f}% of gross sales). This is an observed reversal, not guaranteed recoverable revenue.")
        st.write(f"• Illustratively, preventing 10% of observed returns corresponds to **{MONEY.format(kpis['returned']*.10)}**; this is a scenario, not a forecast.")
    if not price_summary.empty:
        highest = price_summary.sort_values("ReturnRate", ascending=False).iloc[0]
        st.write(f"• Highest observed return-line share: price bracket **{highest.PriceBracket}**, at **{highest.ReturnRate:.1f}%**. Consider sample sizes and test results before acting.")
    if "Category" not in filtered: st.write("• Category comparisons are unavailable because no product-category field is mapped.")
    if "Discount" not in filtered: st.write("• Discount-led recovery opportunities cannot be assessed from this dataset.")
    insight_rfm = calculate_rfm(filtered)
    if not insight_rfm.empty:
        segment_value = insight_rfm.groupby("Customer_Segment").Monetary.sum().sort_values(ascending=False)
        if len(segment_value): st.write(f"• **{segment_value.index[0]}** have the largest total monetary value ({MONEY.format(segment_value.iloc[0])}); consider segment size and value when prioritizing retention effort.")
    st.caption("Recovery examples are scenarios, not forecasts. Statistical associations do not establish causes; intervention costs affect business value.")

with audit_tab:
    st.subheader("Dataset audit")
    st.caption("Counts describe the selected dataset before global filters. Review data quality before treating results as business-ready.")
    a, b, c, d = st.columns(4)
    a.metric("Records", f"{report['rows']:,}"); b.metric("Unique customers", f"{report['customers']:,}"); c.metric("Unique transactions", f"{report['transactions']:,}"); d.metric("Exact duplicate rows", f"{report['duplicates']:,}")
    a, b, c, d = st.columns(4)
    a.metric("Invalid / missing dates", f"{report['invalid_dates']:,}"); b.metric("Negative quantities", f"{report['negative_quantity']:,}"); c.metric("Negative prices", f"{report['negative_price']:,}"); d.metric("Zero-value lines", f"{report['zero_value']:,}")
    if pd.notna(report["date_min"]): st.write(f"**Available date range:** {report['date_min']:%d %b %Y} – {report['date_max']:%d %b %Y}")
    st.write(f"**Available countries/regions:** {report['countries']:,} · **Product categories:** {report['categories']:,}")
    st.write(f"**Qualifying purchase rows:** {report['purchase_rows']:,} · **Return rows:** {report['return_rows']:,} · **Cancellation rows:** {report['cancellation_rows']:,}")
    if mode == "Upload a transaction CSV":
        mapping_table = pd.DataFrame([{"Required analytical field":FIELD_SPECS[key][0], "Mapped CSV column":mapping.get(key, "Not mapped"), "Required":required} for key, (_, required) in FIELD_SPECS.items()])
        st.markdown("**Column mapping**"); st.dataframe(mapping_table, hide_index=True, use_container_width=True)
    missing_table = report["missing_by_column"].rename("Missing values").to_frame()
    missing_table["Missing %"] = (missing_table["Missing values"] / max(report["rows"], 1) * 100).round(2)
    st.markdown("**Missing values by source column**"); st.dataframe(missing_table, use_container_width=True)
    notes = []
    if report["duplicates"]: notes.append(f"{report['duplicates']:,} duplicate source rows; none are silently removed.")
    if report["invalid_dates"]: notes.append(f"{report['invalid_dates']:,} missing/invalid dates are excluded from time analysis.")
    if report["negative_quantity"]: notes.append(f"{report['negative_quantity']:,} negative-quantity rows are return/cancellation indicators, not purchases.")
    if report["negative_price"]: notes.append(f"{report['negative_price']:,} negative prices are excluded from qualifying purchases.")
    if not report["countries"]: notes.append("No region field is available; geographic charts and region test are unavailable.")
    if not report["categories"]: notes.append("No category field is available; category-level analysis is unavailable.")
    if notes: st.warning("**Audit notes**\n\n" + "\n\n".join("- " + item for item in notes))
    else: st.success("No common quality flags were detected by these checks.")
    st.markdown("**Prepared data preview**")
    preview = [col for col in ["InvoiceNo", "CustomerID", "InvoiceDate", "Quantity", "UnitPrice", "Description", "Country", "Category", "_line_amount", "_is_cancellation", "_is_purchase", "_is_return"] if col in prepared]
    st.dataframe(prepared[preview].head(100), use_container_width=True, hide_index=True)

st.sidebar.divider()
st.sidebar.caption("Commerce Intelligence · Executive BI\nRevenue, retention, and RFM analysis")
