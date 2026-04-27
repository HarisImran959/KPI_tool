"""
Self-Service KPI Analytics Engine
Production-grade rewrite — safe groupby, clean schema, defensive pandas handling.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import traceback
from io import BytesIO

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="KPI Analytics Engine",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# DESIGN SYSTEM  ──  Clean Light Theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* ── Base ── */
.stApp {
    background: #f5f7fa;
    color: #1a202c;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
    box-shadow: 2px 0 8px rgba(0,0,0,0.04);
}
section[data-testid="stSidebar"] * { color: #374151 !important; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #111827 !important; font-weight: 700 !important; }
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stMultiSelect label {
    color: #6b7280 !important;
    font-size: 0.73rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.07em;
}
section[data-testid="stSidebar"] hr { border-color: #e5e7eb !important; }

/* ── Page header banner ── */
.page-header {
    background: linear-gradient(135deg, #1e40af 0%, #3b82f6 60%, #60a5fa 100%);
    border-radius: 14px;
    padding: 1.8rem 2.2rem;
    margin-bottom: 1.8rem;
    box-shadow: 0 4px 20px rgba(59,130,246,0.22);
}
.page-header h1 {
    font-size: 1.65rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0;
    letter-spacing: -0.3px;
    text-shadow: 0 1px 3px rgba(0,0,0,0.15);
}
.page-header p {
    color: rgba(255,255,255,0.82);
    font-size: 0.87rem;
    margin: 0.3rem 0 0;
    font-weight: 400;
}

/* ── KPI Cards ── */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
}
.kpi-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    transition: box-shadow 0.2s;
}
.kpi-card:hover { box-shadow: 0 4px 12px rgba(0,0,0,0.10); }
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 4px;
    background: var(--accent, #3b82f6);
    border-radius: 12px 12px 0 0;
}
.kpi-card .kpi-label {
    font-size: 0.67rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #9ca3af;
    margin-bottom: 0.45rem;
}
.kpi-card .kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.85rem;
    font-weight: 600;
    color: #111827;
    line-height: 1.1;
}
.kpi-card .kpi-sub {
    font-size: 0.72rem;
    color: #9ca3af;
    margin-top: 0.3rem;
}

/* ── Section headers ── */
.section-hdr {
    font-size: 0.67rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #9ca3af;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid #e5e7eb;
    margin: 1.6rem 0 1rem;
}

/* ── Pill badges ── */
.pill {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 20px;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace;
}
.pill-blue   { background: #dbeafe; color: #1d4ed8; border: 1px solid #bfdbfe; }
.pill-green  { background: #dcfce7; color: #15803d; border: 1px solid #bbf7d0; }
.pill-amber  { background: #fef9c3; color: #92400e; border: 1px solid #fde68a; }
.pill-purple { background: #ede9fe; color: #6d28d9; border: 1px solid #ddd6fe; }

/* ── Table ── */
.styled-table { width:100%; border-collapse:collapse; font-size:0.83rem; }
.styled-table th {
    background: #f8fafc;
    color: #6b7280;
    font-weight: 700;
    font-size: 0.66rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    padding: 0.6rem 1rem;
    text-align: left;
    border-bottom: 2px solid #e5e7eb;
    font-family: 'JetBrains Mono', monospace;
}
.styled-table td { padding:0.52rem 1rem; border-bottom:1px solid #f1f5f9; color:#374151; }
.styled-table tr:hover td { background:#f8fafc; }
.styled-table tbody tr:last-child td { border-bottom: none; }

/* ── Alert boxes ── */
.alert { border-radius: 10px; padding: 0.85rem 1.1rem; font-size: 0.83rem; margin-bottom: 0.75rem; }
.alert-error   { background: #fef2f2; border: 1px solid #fecaca; color: #b91c1c; }
.alert-warn    { background: #fffbeb; border: 1px solid #fde68a; color: #92400e; }
.alert-info    { background: #eff6ff; border: 1px solid #bfdbfe; color: #1d4ed8; }
.alert-success { background: #f0fdf4; border: 1px solid #bbf7d0; color: #15803d; }

/* ── Tabs ── */
div[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 4px;
    gap: 3px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
div[data-testid="stTabs"] [data-baseweb="tab"] {
    background: transparent;
    border-radius: 7px;
    color: #6b7280;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.8rem;
    font-weight: 600;
}
div[data-testid="stTabs"] [aria-selected="true"] {
    background: #1e40af !important;
    color: #ffffff !important;
}

/* ── Regular buttons ── */
.stButton > button {
    background: #ffffff !important;
    color: #374151 !important;
    border: 1.5px solid #d1d5db !important;
    border-radius: 8px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    padding: 0.45rem 1.1rem !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.07) !important;
    transition: all 0.15s !important;
}
.stButton > button:hover {
    background: #f9fafb !important;
    border-color: #9ca3af !important;
    box-shadow: 0 2px 6px rgba(0,0,0,0.10) !important;
}

/* ── Download buttons ── */
.stDownloadButton > button {
    background: linear-gradient(135deg, #1e40af 0%, #2563eb 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.83rem !important;
    font-weight: 700 !important;
    padding: 0.52rem 1.3rem !important;
    box-shadow: 0 2px 8px rgba(37,99,235,0.30) !important;
    transition: all 0.15s !important;
}
.stDownloadButton > button:hover {
    background: linear-gradient(135deg, #1d3ca8 0%, #1d4ed8 100%) !important;
    box-shadow: 0 4px 14px rgba(37,99,235,0.40) !important;
    transform: translateY(-1px) !important;
}

/* ── File uploader ── */
div[data-testid="stFileUploader"] {
    background: #ffffff;
    border: 2px dashed #d1d5db;
    border-radius: 12px;
    padding: 0.5rem;
}
div[data-testid="stFileUploader"]:hover {
    border-color: #3b82f6;
}

/* ── Expander ── */
details {
    background: #ffffff;
    border: 1px solid #e5e7eb !important;
    border-radius: 10px !important;
    margin-bottom: 0.5rem;
}
summary {
    font-weight: 600 !important;
    color: #374151 !important;
    padding: 0.75rem 1rem !important;
}

/* ── Sidebar selectbox / multiselect inputs ── */
div[data-baseweb="select"] > div {
    background: #f9fafb !important;
    border-color: #e5e7eb !important;
    border-radius: 8px !important;
}

/* ── DataFrame ── */
.stDataFrame { border-radius: 10px; overflow: hidden; border: 1px solid #e5e7eb; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #f1f5f9; }
::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #94a3b8; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
ALL_KPIS = ["Sum", "Average", "Count", "Distinct Count", "Minimum", "Maximum",
            "MoM Growth", "YoY Growth"]

KPI_ACCENTS = {
    "Sum":           "#3b82f6",
    "Average":       "#8b5cf6",
    "Count":         "#06b6d4",
    "Distinct Count":"#f59e0b",
    "Minimum":       "#10b981",
    "Maximum":       "#ef4444",
    "MoM Growth":    "#f97316",
    "YoY Growth":    "#ec4899",
}


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING  ── safe, with type coercion
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    try:
        if filename.lower().endswith(".csv"):
            df = pd.read_csv(BytesIO(file_bytes), low_memory=False)
        else:
            df = pd.read_excel(BytesIO(file_bytes))
    except Exception as e:
        raise ValueError(f"Could not parse file: {e}")

    # Deduplicate column names immediately
    cols = pd.Series(df.columns)
    for dup in cols[cols.duplicated()].unique():
        mask = cols == dup
        cols[mask] = [f"{dup}" if i == 0 else f"{dup}_{i}"
                      for i, _ in enumerate(mask[mask].index)]
    df.columns = cols.tolist()

    return df


def detect_date_columns(df: pd.DataFrame) -> list[str]:
    """Return columns that are already datetime or can be safely parsed."""
    detected = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            detected.append(col)
        elif df[col].dtype == object:
            sample = df[col].dropna().head(50)
            try:
                parsed = pd.to_datetime(sample, errors="raise", infer_datetime_format=True)
                if parsed.notna().mean() >= 0.8:
                    detected.append(col)
            except Exception:
                pass
    return detected


def coerce_date_column(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, errors="coerce", infer_datetime_format=True)


# ─────────────────────────────────────────────────────────────────────────────
# SAFE GROUPBY AGGREGATION  ── the core fix
# Returns a DataFrame with exactly these columns: [group_col, "Value"]
# No reset_index() abuse, no duplicate column conflicts.
# ─────────────────────────────────────────────────────────────────────────────
def safe_groupby_agg(df: pd.DataFrame, group_col: str,
                     value_col: str, agg_func) -> pd.DataFrame:
    """
    Aggregates df[value_col] grouped by group_col using agg_func.
    Returns clean DataFrame: [group_col, 'Value'] — no conflicts.
    """
    # Work on explicit copies of the two columns we need
    work = df[[group_col, value_col]].copy()
    work.columns = ["__group__", "__value__"]

    grouped = work.groupby("__group__", sort=True, dropna=False)

    agg_result: pd.Series = agg_func(grouped["__value__"])

    out = pd.DataFrame({
        group_col: agg_result.index,
        "Value":   agg_result.values,
    }).reset_index(drop=True)

    return out


AGG_MAP = {
    "Sum":           lambda g: g.sum(),
    "Average":       lambda g: g.mean(),
    "Count":         lambda g: g.count(),
    "Distinct Count":lambda g: g.nunique(),
    "Minimum":       lambda g: g.min(),
    "Maximum":       lambda g: g.max(),
}

SCALAR_MAP = {
    "Sum":           lambda s: s.sum(),
    "Average":       lambda s: s.mean(),
    "Count":         lambda s: s.count(),
    "Distinct Count":lambda s: s.nunique(),
    "Minimum":       lambda s: s.min(),
    "Maximum":       lambda s: s.max(),
}


# ─────────────────────────────────────────────────────────────────────────────
# KPI COMPUTATION LAYER
# Each function returns: {"kpi", "group_col"?, "label", "df", "scalar"?}
# ─────────────────────────────────────────────────────────────────────────────

def compute_simple_kpi(df, kpi, value_col, group_col=None):
    """Sum / Average / Count / Distinct Count / Min / Max."""
    result = {"kpi": kpi, "label": f"{kpi} of {value_col}"}

    if group_col:
        # Validate both columns exist
        if group_col not in df.columns:
            raise KeyError(f"Group column '{group_col}' not found in dataset.")
        if value_col not in df.columns:
            raise KeyError(f"Value column '{value_col}' not found in dataset.")

        # Safety: if group_col == value_col, that's a schema conflict
        if group_col == value_col:
            raise ValueError("Group By column and Value column cannot be the same.")

        agg_df = safe_groupby_agg(df, group_col, value_col, AGG_MAP[kpi])

        if agg_df.empty:
            raise ValueError(f"Aggregation for '{kpi}' produced an empty result.")

        result["group_col"] = group_col
        result["df"] = agg_df

    else:
        if value_col not in df.columns:
            raise KeyError(f"Column '{value_col}' not found in dataset.")

        scalar_val = SCALAR_MAP[kpi](df[value_col].dropna())

        result["scalar"] = scalar_val
        result["df"] = pd.DataFrame({
            "KPI":   [kpi],
            "Column":[value_col],
            "Value": [scalar_val],
        })

    return result


def compute_growth_kpi(df, kpi, date_col, value_col):
    """MoM Growth / YoY Growth — returns period-over-period table."""

    if date_col not in df.columns:
        raise KeyError(f"Date column '{date_col}' not found.")
    if value_col not in df.columns:
        raise KeyError(f"Value column '{value_col}' not found.")

    # Work on a safe copy with only what we need
    work = df[[date_col, value_col]].copy()
    work.columns = ["__date__", "__value__"]

    # Coerce date safely
    work["__date__"] = coerce_date_column(work["__date__"])
    work = work.dropna(subset=["__date__", "__value__"])

    if work.empty:
        raise ValueError("No valid rows remain after removing nulls from date/value columns.")

    work = work.sort_values("__date__")

    if kpi == "MoM Growth":
        work["__period__"] = work["__date__"].dt.to_period("M")
        period_label = "Month"
    else:  # YoY
        work["__period__"] = work["__date__"].dt.to_period("Y")
        period_label = "Year"

    grouped = (
        work.groupby("__period__", sort=True)["__value__"]
        .sum()
    )

    if grouped.empty:
        raise ValueError("No data to compute growth after grouping.")

    pct_change = grouped.pct_change() * 100

    out = pd.DataFrame({
        period_label: grouped.index.astype(str),
        "Value":      grouped.values.round(2),
        "Growth %":   pct_change.values.round(2),
    }).reset_index(drop=True)

    return {
        "kpi":          kpi,
        "label":        f"{kpi} — {value_col}",
        "period_label": period_label,
        "df":           out,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CHART BUILDER  ── never crashes, always handles missing data
# ─────────────────────────────────────────────────────────────────────────────

PLOTLY_THEME = dict(
    paper_bgcolor="#ffffff",
    plot_bgcolor="#f8fafc",
    font_family="Plus Jakarta Sans",
    font_color="#374151",
)

def safe_chart(result: dict, chart_type: str, accent: str):
    df_chart = result["df"].copy()

    # Determine x and y columns robustly
    group_col  = result.get("group_col") or result.get("period_label")
    x_col      = group_col or df_chart.columns[0]

    # Find the best numeric y column
    num_cols = [c for c in df_chart.columns if pd.api.types.is_numeric_dtype(df_chart[c])]
    if not num_cols:
        st.markdown('<div class="alert alert-warn">⚠️ No numeric column available for this chart.</div>',
                    unsafe_allow_html=True)
        return

    y_col = "Value" if "Value" in num_cols else num_cols[-1]

    # Drop rows where y is null or inf
    df_chart = df_chart.replace([np.inf, -np.inf], np.nan).dropna(subset=[y_col])

    if df_chart.empty:
        st.markdown('<div class="alert alert-warn">⚠️ No data to visualize after removing nulls.</div>',
                    unsafe_allow_html=True)
        return

    # Ensure x_col exists
    if x_col not in df_chart.columns:
        x_col = df_chart.columns[0]

    # Convert x to string for categorical axes
    df_chart[x_col] = df_chart[x_col].astype(str)

    try:
        if chart_type == "KPI Card":
            total = df_chart[y_col].sum()
            _render_kpi_card(result["label"], total, accent)
            return

        elif chart_type == "Bar Chart":
            fig = px.bar(df_chart, x=x_col, y=y_col,
                         color_discrete_sequence=[accent])

        elif chart_type == "Line Chart":
            fig = px.line(df_chart, x=x_col, y=y_col,
                          markers=True,
                          color_discrete_sequence=[accent])

        elif chart_type == "Pie Chart":
            fig = px.pie(df_chart, names=x_col, values=y_col,
                         color_discrete_sequence=px.colors.sequential.Blues_r)

        elif chart_type == "Donut Chart":
            fig = px.pie(df_chart, names=x_col, values=y_col,
                         hole=0.55,
                         color_discrete_sequence=px.colors.sequential.Purples_r)

        elif chart_type == "Area Chart":
            fig = px.area(df_chart, x=x_col, y=y_col,
                          color_discrete_sequence=[accent])

        elif chart_type == "Scatter Plot":
            fig = px.scatter(df_chart, x=x_col, y=y_col,
                             color_discrete_sequence=[accent])

        else:
            fig = px.bar(df_chart, x=x_col, y=y_col,
                         color_discrete_sequence=[accent])

        fig.update_layout(
            **PLOTLY_THEME,
            margin=dict(l=20, r=20, t=30, b=20),
            xaxis=dict(gridcolor="#e5e7eb", linecolor="#e5e7eb"),
            yaxis=dict(gridcolor="#e5e7eb", linecolor="#e5e7eb"),
        )
        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.markdown(
            f'<div class="alert alert-error">Chart error: {_friendly_error(e)}</div>',
            unsafe_allow_html=True,
        )


def _render_kpi_card(label, value, accent):
    formatted = _fmt_number(value)
    st.markdown(f"""
    <div class="kpi-card" style="--accent:{accent};max-width:320px;margin:0 auto;padding:2rem;">
      <div class="kpi-label">{label}</div>
      <div class="kpi-value">{formatted}</div>
    </div>
    """, unsafe_allow_html=True)


def _fmt_number(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    if isinstance(val, (int, np.integer)):
        return f"{val:,}"
    if abs(val) >= 1_000_000:
        return f"{val/1_000_000:.2f}M"
    if abs(val) >= 1_000:
        return f"{val:,.2f}"
    return f"{val:.4g}"


def _friendly_error(e: Exception) -> str:
    msg = str(e).lower()
    raw = str(e)

    if "cannot insert" in msg and "already exists" in msg:
        col = raw.split("cannot insert ")[-1].split(",")[0].strip()
        return (f"A column named <strong>\"{col}\"</strong> already exists in the result. "
                "This usually happens when the same KPI is selected more than once, "
                "or your dataset already has a column with that name. "
                "Try removing duplicate KPI selections from the sidebar.")
    if "already exists" in msg or "duplicate" in msg:
        return ("A column name conflict was detected. "
                "Try choosing a different <strong>Group By</strong> column — "
                "it may share a name with a calculated column.")
    if "not in index" in msg or "keyerror" in msg or "not found" in msg:
        return ("A required column could not be found. "
                "Please re-check your <strong>column selections</strong> in the sidebar — "
                "the column may have been renamed or removed.")
    if "cannot convert" in msg or "could not convert" in msg:
        return ("Data type mismatch detected. "
                "Make sure the selected column contains <strong>numbers only</strong> "
                "(no text, symbols, or blanks mixed in).")
    if "valueerror" in msg:
        return ("Invalid value encountered. "
                "Check that your selected columns contain the expected data type.")
    if "empty" in msg or "no data" in msg:
        return ("The result came back empty. "
                "Check your column selection — the column may be entirely blank, "
                "or your filters may be too restrictive.")
    if "memory" in msg:
        return ("The dataset is too large to process in memory. "
                "Try uploading a smaller file or filtering rows before uploading.")
    if "permission" in msg or "access" in msg:
        return "File access was denied. Make sure the file is not open in another program."
    if "no such file" in msg:
        return "The file could not be found. Please re-upload it."
    if "excel" in msg or "openpyxl" in msg:
        return ("Excel export failed. Run <code>pip install openpyxl</code> "
                "in your terminal to enable Excel downloads.")
    # Fallback — show truncated raw message in plain language
    short = raw[:100] + ("…" if len(raw) > 100 else "")
    return f"An unexpected error occurred: <em>{short}</em>"


# ─────────────────────────────────────────────────────────────────────────────
# EXPORT
# ─────────────────────────────────────────────────────────────────────────────
def results_to_excel(results: list[dict]) -> bytes:
    buf = BytesIO()
    try:
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            for res in results:
                sheet_name = res["kpi"][:28].replace("/", "-").replace("\\", "-")
                res["df"].to_excel(writer, sheet_name=sheet_name, index=False)
        return buf.getvalue()
    except Exception:
        return b""


# ─────────────────────────────────────────────────────────────────────────────
# ── APP LAYOUT ───────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="page-header">
  <h1>📊 KPI Analytics Engine</h1>
  <p>Upload a dataset · Configure KPIs · Explore insights — no SQL needed</p>
</div>
""", unsafe_allow_html=True)

# ── FILE UPLOAD ───────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx", "xls"],
    help="Supports .csv, .xlsx, .xls",
    label_visibility="collapsed",
)

if not uploaded_file:
    st.markdown("""
    <div class="alert alert-info" style="text-align:center;padding:2rem">
      📂 &nbsp; Upload a <strong>CSV</strong> or <strong>Excel</strong> file to begin
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
try:
    df = load_file(uploaded_file.read(), uploaded_file.name)
except Exception as e:
    st.markdown(f'<div class="alert alert-error">❌ {_friendly_error(e)}</div>',
                unsafe_allow_html=True)
    st.stop()

# Detect column types
date_cols    = detect_date_columns(df)
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
all_cols     = df.columns.tolist()

# Coerce detected date columns in-place
for dc in date_cols:
    df[dc] = coerce_date_column(df[dc])

# ── SIDEBAR CONFIG ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ KPI Configuration")
    st.markdown("---")

    selected_kpis = st.multiselect(
        "Select KPIs to compute",
        ALL_KPIS,
        default=[],
        help="Choose one or more KPIs to analyse"
    )

    group_col = st.selectbox(
        "Group By column (optional)",
        ["None"] + all_cols,
        help="Split results by a categorical dimension"
    )
    if group_col == "None":
        group_col = None

    st.markdown("---")

    # Per-KPI column selection
    kpi_config: dict[str, dict] = {}

    for kpi in selected_kpis:
        st.markdown(f"**{kpi}**")

        if kpi in ("MoM Growth", "YoY Growth"):
            if not date_cols:
                st.markdown(
                    f'<div class="alert alert-warn" style="font-size:0.75rem">No date columns detected for {kpi}.</div>',
                    unsafe_allow_html=True
                )
                continue

            date_col = st.selectbox(
                "Date column",
                date_cols,
                key=f"date_{kpi}"
            )
            if not numeric_cols:
                st.warning("No numeric columns available.")
                continue
            value_col = st.selectbox(
                "Value column",
                numeric_cols,
                key=f"val_{kpi}"
            )
            kpi_config[kpi] = {"type": "growth", "date_col": date_col, "value_col": value_col}

        elif kpi in ("Count", "Distinct Count"):
            col = st.selectbox("Column", all_cols, key=f"col_{kpi}")
            kpi_config[kpi] = {"type": "simple", "value_col": col}

        else:
            if not numeric_cols:
                st.warning("No numeric columns found.")
                continue
            col = st.selectbox("Column", numeric_cols, key=f"col_{kpi}")
            kpi_config[kpi] = {"type": "simple", "value_col": col}

    if not selected_kpis:
        st.info("Select at least one KPI above.")


# ── MAIN TABS ─────────────────────────────────────────────────────────────────
tab_data, tab_kpi, tab_viz, tab_export = st.tabs([
    "📄  Data Preview",
    "📊  KPI Results",
    "📈  Visualizations",
    "📥  Export",
])

# ───────────────────────────────────────────────────────
# TAB 1: DATA PREVIEW
# ───────────────────────────────────────────────────────
with tab_data:
    r, c = df.shape

    # Mini stats row
    num_nulls = int(df.isna().sum().sum())
    completeness = round((1 - num_nulls / max(r * c, 1)) * 100, 1)

    st.markdown(f"""
    <div class="kpi-grid">
      <div class="kpi-card" style="--accent:#3b82f6">
        <div class="kpi-label">Rows</div>
        <div class="kpi-value">{r:,}</div>
      </div>
      <div class="kpi-card" style="--accent:#8b5cf6">
        <div class="kpi-label">Columns</div>
        <div class="kpi-value">{c}</div>
      </div>
      <div class="kpi-card" style="--accent:#06b6d4">
        <div class="kpi-label">Numeric Cols</div>
        <div class="kpi-value">{len(numeric_cols)}</div>
      </div>
      <div class="kpi-card" style="--accent:#f59e0b">
        <div class="kpi-label">Date Cols</div>
        <div class="kpi-value">{len(date_cols)}</div>
      </div>
      <div class="kpi-card" style="--accent:#10b981">
        <div class="kpi-label">Completeness</div>
        <div class="kpi-value">{completeness}%</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-hdr">Column Schema</div>', unsafe_allow_html=True)

    schema_rows = ""
    for col in df.columns:
        dtype  = str(df[col].dtype)
        nulls  = int(df[col].isna().sum())
        uniq   = df[col].nunique()
        is_date = col in date_cols
        is_num  = col in numeric_cols
        tag = (
            '<span class="pill pill-amber">date</span>' if is_date
            else '<span class="pill pill-green">numeric</span>' if is_num
            else '<span class="pill pill-blue">text</span>'
        )
        schema_rows += f"""<tr>
          <td style="font-family:'JetBrains Mono',monospace;font-weight:500">{col}</td>
          <td>{tag}</td>
          <td style="font-family:'JetBrains Mono',monospace;color:#6b7280">{dtype}</td>
          <td style="text-align:center">{nulls}</td>
          <td style="text-align:center">{uniq:,}</td>
        </tr>"""

    st.markdown(f"""
    <table class="styled-table">
      <thead><tr><th>Column</th><th>Type</th><th>Dtype</th><th>Nulls</th><th>Unique</th></tr></thead>
      <tbody>{schema_rows}</tbody>
    </table>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-hdr">Data Preview — first 50 rows</div>', unsafe_allow_html=True)
    st.dataframe(df.head(50), use_container_width=True, height=320)


# ───────────────────────────────────────────────────────
# COMPUTE ALL KPIs  (done once, shared across tabs)
# ───────────────────────────────────────────────────────
computed_results: list[dict] = []
computation_errors: list[tuple[str, str]] = []

for kpi, cfg in kpi_config.items():
    try:
        if cfg["type"] == "growth":
            res = compute_growth_kpi(df, kpi, cfg["date_col"], cfg["value_col"])
        else:
            res = compute_simple_kpi(df, kpi, cfg["value_col"], group_col)
        computed_results.append(res)
    except Exception as e:
        computation_errors.append((kpi, _friendly_error(e)))


# ───────────────────────────────────────────────────────
# TAB 2: KPI RESULTS
# ───────────────────────────────────────────────────────
with tab_kpi:
    if computation_errors:
        for kpi_name, err_msg in computation_errors:
            st.markdown(
                f'<div class="alert alert-error">❌ <strong>{kpi_name}</strong>: {err_msg}</div>',
                unsafe_allow_html=True
            )

    if not computed_results:
        st.markdown(
            '<div class="alert alert-info">Configure KPIs in the sidebar and they will appear here.</div>',
            unsafe_allow_html=True
        )
    else:
        # Summary cards for scalar KPIs
        scalar_results = [r for r in computed_results if "scalar" in r]
        if scalar_results:
            st.markdown('<div class="section-hdr">KPI Summary</div>', unsafe_allow_html=True)
            st.markdown('<div class="kpi-grid">', unsafe_allow_html=True)
            for res in scalar_results:
                accent = KPI_ACCENTS.get(res["kpi"], "#3b82f6")
                val    = _fmt_number(res["scalar"])
                st.markdown(f"""
                <div class="kpi-card" style="--accent:{accent}">
                  <div class="kpi-label">{res['label']}</div>
                  <div class="kpi-value">{val}</div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # Detailed tables for all KPIs
        st.markdown('<div class="section-hdr">Detailed Results</div>', unsafe_allow_html=True)
        for res in computed_results:
            with st.expander(f"📋 {res['label']}", expanded=True):
                st.dataframe(
                    res["df"],
                    use_container_width=True,
                    hide_index=True,
                )


# ───────────────────────────────────────────────────────
# TAB 3: VISUALIZATIONS
# ───────────────────────────────────────────────────────
with tab_viz:
    if not computed_results:
        st.markdown(
            '<div class="alert alert-info">No KPIs computed yet. Set up KPIs in the sidebar first.</div>',
            unsafe_allow_html=True
        )
    else:
        kpi_labels = [r["label"] for r in computed_results]
        selected_label = st.selectbox("Select KPI to visualise", kpi_labels)
        selected_result = next(r for r in computed_results if r["label"] == selected_label)

        chart_type = st.selectbox(
            "Chart type",
            ["Bar Chart", "Line Chart", "Area Chart", "Pie Chart",
             "Donut Chart", "Scatter Plot", "KPI Card"]
        )

        accent = KPI_ACCENTS.get(selected_result["kpi"], "#3b82f6")
        safe_chart(selected_result, chart_type, accent)

        # Show raw data beneath the chart
        with st.expander("View raw data"):
            st.dataframe(selected_result["df"], use_container_width=True, hide_index=True)


# ───────────────────────────────────────────────────────
# TAB 4: EXPORT
# ───────────────────────────────────────────────────────
with tab_export:
    st.markdown('<div class="section-hdr">Download Results</div>', unsafe_allow_html=True)

    if not computed_results:
        st.markdown(
            '<div class="alert alert-info">No results to export yet.</div>',
            unsafe_allow_html=True
        )
    else:
        try:
            # ── Safely build combined dataframe ──────────────────────────────
            # Guard against "KPI" column already existing (scalar KPI results
            # already contain a "KPI" column — inserting again would crash).
            all_dfs = []
            for res in computed_results:
                tmp = res["df"].copy()
                if "KPI" not in tmp.columns:
                    tmp.insert(0, "KPI", res["kpi"])
                else:
                    # Column already there — just make sure it's at position 0
                    cols = ["KPI"] + [c for c in tmp.columns if c != "KPI"]
                    tmp = tmp[cols]
                all_dfs.append(tmp)

            combined_df = pd.concat(all_dfs, ignore_index=True)
            csv_bytes   = combined_df.to_csv(index=False).encode("utf-8")

            col_a, col_b = st.columns(2)

            with col_a:
                st.download_button(
                    "⬇  Download as CSV",
                    data=csv_bytes,
                    file_name="kpi_results.csv",
                    mime="text/csv",
                )

            with col_b:
                excel_bytes = results_to_excel(computed_results)
                if excel_bytes:
                    st.download_button(
                        "⬇  Download as Excel (one sheet per KPI)",
                        data=excel_bytes,
                        file_name="kpi_results.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    )
                else:
                    st.markdown(
                        '<div class="alert alert-warn">⚠️ Excel export unavailable. '
                        'Run <code>pip install openpyxl</code> to enable it.</div>',
                        unsafe_allow_html=True,
                    )

            st.markdown('<div class="section-hdr">Combined Results Preview</div>',
                        unsafe_allow_html=True)
            st.dataframe(combined_df, use_container_width=True, hide_index=True)

        except Exception as export_err:
            st.markdown(f"""
            <div class="alert alert-error">
              <strong>⚠️ Could not prepare the export.</strong><br>
              {_friendly_error(export_err)}<br><br>
              <span style="font-size:0.78rem;opacity:0.8">
                Try re-selecting your KPIs in the sidebar, then come back to this tab.
              </span>
            </div>
            """, unsafe_allow_html=True)