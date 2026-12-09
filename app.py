import os
import streamlit as st
import pandas as pd
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Poverty Statistics (2018–2021)",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Poverty Dataset Dashboard (2018–2021)")
st.markdown("Explore regional and annual poverty trends from **2018 to 2021**.")

# Candidate filenames in the repository root
CANDIDATE_FILES = [
    "poverty_2018_2021.csv",
    "poverty 2018-2021.csv",
    "poverty_2018-2021.csv",
    "poverty 2018_2021.csv",
    "Poverty 2018-2021.csv",
    "Poverty_2018_2021.csv",
    "poverty_2018_2021.xlsx",
    "poverty 2018-2021.xlsx",
    "Poverty 2018-2021.xlsx",
]


def find_dataset_file():
    for file_name in CANDIDATE_FILES:
        if os.path.exists(file_name):
            return file_name

    # Fallback: check any CSV or XLSX file in the current directory
    for file_name in sorted(os.listdir(".")):
        lower_name = file_name.lower()
        if ("poverty" in lower_name or "2018" in lower_name or "2021" in lower_name) and (
            lower_name.endswith(".csv") or lower_name.endswith(".xlsx")
        ):
            return file_name

    return None


@st.cache_data
def load_data(file_path):
    if file_path.lower().endswith(".xlsx"):
        df = pd.read_excel(file_path)
    else:
        df = pd.read_csv(file_path)

    df.columns = df.columns.str.strip()

    # Normalize common year column names if present
    for col in df.columns:
        if col.lower() in ["year", "yr"]:
            df.rename(columns={col: "Year"}, inplace=True)
            break

    return df


dataset_path = find_dataset_file()

if not dataset_path:
    st.error(
        "Dataset not found in the root of your GitHub repository. "
        "Please upload your CSV or Excel file (such as `poverty_2018_2021.csv`) to the same folder as `app.py`."
    )
    st.stop()

df = load_data(dataset_path)

if df.empty:
    st.warning(f"The file `{dataset_path}` was found, but it contains no rows.")
    st.stop()

st.caption(f"Loaded dataset: `{dataset_path}` ({len(df):,} rows, {len(df.columns)} columns)")

# --- Sidebar Filters ---
st.sidebar.header("Filter Data")

numeric_cols = df.select_dtypes(include="number").columns.tolist()
categorical_cols = [c for c in df.select_dtypes(exclude="number").columns.tolist() if c != "Year"]

filtered_df = df.copy()

# Year filter
if "Year" in filtered_df.columns:
    years = sorted(filtered_df["Year"].dropna().unique())
    if years:
        selected_years = st.sidebar.multiselect("Select Year(s)", years, default=years)
        if selected_years:
            filtered_df = filtered_df[filtered_df["Year"].isin(selected_years)]

# Category / Region / Location filter
group_col = None
if categorical_cols:
    group_col = st.sidebar.selectbox("Category / Location Column", categorical_cols, index=0)
    unique_groups = sorted(filtered_df[group_col].dropna().astype(str).unique())
    default_groups = unique_groups[:10] if len(unique_groups) > 10 else unique_groups
    selected_groups = st.sidebar.multiselect(
        f"Filter by {group_col}",
        unique_groups,
        default=default_groups
    )
    if selected_groups:
        filtered_df = filtered_df[filtered_df[group_col].astype(str).isin(selected_groups)]

# Metric selector
if not numeric_cols:
    st.warning("No numeric columns detected in the dataset to plot metrics.")
    st.dataframe(filtered_df, use_container_width=True)
    st.stop()

metric_col = st.sidebar.selectbox("Select Indicator / Metric", numeric_cols, index=0)

# --- Key Metrics Row ---
col1, col2, col3 = st.columns(3)
col1.metric("Filtered Records", f"{len(filtered_df):,}")

if filtered_df[metric_col].dropna().empty:
    col2.metric(f"Average {metric_col}", "N/A")
    col3.metric(f"Highest {metric_col}", "N/A")
else:
    col2.metric(f"Average {metric_col}", f"{filtered_df[metric_col].mean():,.2f}")
    col3.metric(f"Highest {metric_col}", f"{filtered_df[metric_col].max():,.2f}")

st.divider()

# --- Visualizations ---
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader(f"{metric_col} Comparison")
    if group_col:
        fig_bar = px.bar(
            filtered_df,
            x=group_col,
            y=metric_col,
            color="Year" if "Year" in filtered_df.columns else None,
            barmode="group",
            title=f"{metric_col} by {group_col}"
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        fig_box = px.box(
            filtered_df,
            y=metric_col,
            title=f"Spread of {metric_col}"
        )
        st.plotly_chart(fig_box, use_container_width=True)

with chart_col2:
    st.subheader("Trend / Distribution Overview")
    if "Year" in filtered_df.columns and group_col:
        fig_line = px.line(
            filtered_df,
            x="Year",
            y=metric_col,
            color=group_col,
            markers=True,
            title=f"{metric_col} Trend (2018–2021)"
        )
        st.plotly_chart(fig_line, use_container_width=True)
    elif "Year" in filtered_df.columns:
        yearly_avg = filtered_df.groupby("Year", as_index=False)[metric_col].mean()
        fig_year = px.line(
            yearly_avg,
            x="Year",
            y=metric_col,
            markers=True,
            title=f"Average {metric_col} by Year"
        )
        st.plotly_chart(fig_year, use_container_width=True)
    else:
        fig_hist = px.histogram(
            filtered_df,
            x=metric_col,
            nbins=20,
            title=f"Distribution of {metric_col}"
        )
        st.plotly_chart(fig_hist, use_container_width=True)

# --- Filtered Data Table & CSV Export ---
with st.expander("View Filtered Dataset"):
    st.dataframe(filtered_df, use_container_width=True)
    csv_export = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered CSV",
        data=csv_export,
        file_name="filtered_poverty_2018_2021.csv",
        mime="text/csv"
    )
