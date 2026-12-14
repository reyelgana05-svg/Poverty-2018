from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    RandomForestRegressor,
    GradientBoostingRegressor,
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    r2_score,
    mean_absolute_error,
    mean_squared_error,
)

st.set_page_config(
    page_title="Philippines Poverty Analytics & ML Web App (2018–2021)",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Philippines Poverty Analytics & ML Web Application (2018–2021)")
st.markdown(
    "Complete web application featuring **Descriptive Analytics**, **Predictive Analytics**, "
    "**Model Comparison Matrix**, and **ROC Curve & Confusion Matrix**."
)


@st.cache_data
def load_poverty_data() -> tuple[pd.DataFrame, str]:
    preferred_names = [
        "Data_Cleaning_Poverty_2018_2021.csv",
        "poverty_statistics_2018_2021.csv",
        "poverty_2018_2021.csv",
    ]
    for fname in preferred_names:
        p = Path(fname)
        if p.exists():
            df_loaded = pd.read_csv(p)
            df_loaded.columns = df_loaded.columns.str.strip()
            return df_loaded, fname

    csv_files = sorted(Path(".").glob("*.csv"))
    if csv_files:
        fname = csv_files[0].name
        df_loaded = pd.read_csv(csv_files[0])
        df_loaded.columns = df_loaded.columns.str.strip()
        return df_loaded, fname

    raise FileNotFoundError("No CSV dataset found in the repository root.")


try:
    df, loaded_filename = load_poverty_data()
except FileNotFoundError:
    st.error(
        "No `.csv` dataset was found in your GitHub repository root. "
        "Please upload `Data_Cleaning_Poverty_2018_2021.csv` to the root folder and reboot the app."
    )
    st.stop()

if "Region/Province" in df.columns:
    df["Region/Province"] = df["Region/Province"].astype(str).str.strip()

for col in df.columns:
    if col != "Region/Province":
        df[col] = pd.to_numeric(df[col], errors="coerce")

LEVEL_LABELS = {
    0: "National (PHILIPPINES)",
    2: "Regional Level",
    4: "Province / District Level",
}
if "Indent_Level" in df.columns:
    df["Geographic_Level"] = df["Indent_Level"].map(LEVEL_LABELS).fillna("Other")
else:
    df["Geographic_Level"] = "All Records"

# --- Sidebar: Descriptive Filters ---
st.sidebar.header("1. Data & Descriptive Filters")
st.sidebar.caption(f"Loaded CSV: `{loaded_filename}` ({len(df)} rows)")

level_options = df["Geographic_Level"].unique().tolist()
default_levels = ["Province / District Level"] if "Province / District Level" in level_options else level_options

selected_levels = st.sidebar.multiselect(
    "Geographic Level",
    options=level_options,
    default=default_levels,
)

filtered_df = df[df["Geographic_Level"].isin(selected_levels)].copy() if selected_levels else df.copy()

if "Region/Province" in filtered_df.columns:
    area_options = filtered_df["Region/Province"].dropna().unique().tolist()
    selected_areas = st.sidebar.multiselect(
        "Filter Specific Region / Province",
        options=area_options,
        default=[],
    )
    if selected_areas:
        filtered_df = filtered_df[filtered_df["Region/Province"].isin(selected_areas)]

numeric_cols = [c for c in df.select_dtypes(include="number").columns if c != "Indent_Level"]
if not numeric_cols:
    st.error("No numeric columns found in the dataset.")
    st.stop()

default_metric_idx = (
    numeric_cols.index("First Semester Poverty Incidence among Families 2021")
    if "First Semester Poverty Incidence among Families 2021" in numeric_cols
    else 0
)
metric_col = st.sidebar.selectbox("Primary Metric", options=numeric_cols, index=default_metric_idx)

if filtered_df.empty:
    st.warning("No records match your current filter selection.")
    st.stop()

# --- Main Tabs ---
tab_desc, tab_pred, tab_comp, tab_roc = st.tabs(
    [
        "📈 Descriptive Analytics",
        "🤖 Predictive Analytics",
        "📋 Comparison Matrix",
        "🎯 ROC Curve & Confusion Matrix",
    ]
)

# ==============================================================================
# 1. DESCRIPTIVE ANALYTICS
# ==============================================================================
with tab_desc:
    st.subheader("Descriptive Analytics Overview")

    nat_row = df[df["Indent_Level"] == 0] if "Indent_Level" in df.columns else pd.DataFrame()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Records in View", f"{len(filtered_df):,}")
    m2.metric("Mean (Selected)", f"{filtered_df[metric_col].mean():,.2f}")
    m3.metric("Median (Selected)", f"{filtered_df[metric_col].median():,.2f}")
    if not nat_row.empty and metric_col in nat_row.columns and pd.notna(nat_row[metric_col].iloc[0]):
        m4.metric("Philippines Benchmark", f"{nat_row[metric_col].iloc[0]:,.2f}")
    else:
        m4.metric("Max (Selected)", f"{filtered_df[metric_col].max():,.2f}")

    st.divider()
    c1, c2 = st.columns(2)

    with c1:
        top_n = st.slider("Top Areas to Rank", min_value=5, max_value=40, value=15, step=5)
        ranked_df = filtered_df.dropna(subset=[metric_col]).sort_values(by=metric_col, ascending=False).head(top_n)
        fig_bar = px.bar(
            ranked_df,
            x=metric_col,
            y="Region/Province" if "Region/Province" in ranked_df.columns else ranked_df.index.astype(str),
            orientation="h",
            color=metric_col,
            color_continuous_scale="Tealgrn",
            title=f"Top {len(ranked_df)} by {metric_col}",
        )
        fig_bar.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        inc_18 = "First Semester Poverty Incidence among Families 2018"
        inc_21 = "First Semester Poverty Incidence among Families 2021"
        thr_18 = "First Semester Per Capita Poverty Threshold (in PhP) 2018"
        thr_21 = "First Semester Per Capita Poverty Threshold (in PhP) 2021"

        pair_mode = st.radio(
            "Compare 2018 vs. 2021",
            options=["Family Poverty Incidence (%)", "Per Capita Poverty Threshold (PhP)"],
            horizontal=True,
        )
        if pair_mode == "Family Poverty Incidence (%)" and inc_18 in filtered_df.columns and inc_21 in filtered_df.columns:
            pair_df = filtered_df.dropna(subset=[inc_18, inc_21])
            fig_scat = px.scatter(
                pair_df,
                x=inc_18,
                y=inc_21,
                hover_name="Region/Province" if "Region/Province" in pair_df.columns else None,
                color="Geographic_Level",
                title="Family Poverty Incidence (%): 2018 vs. 2021",
            )
            lo = float(min(pair_df[inc_18].min(), pair_df[inc_21].min()))
            hi = float(max(pair_df[inc_18].max(), pair_df[inc_21].max()))
            fig_scat.add_trace(
                go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="2018 = 2021 Line", line=dict(dash="dash", color="gray"))
            )
            st.plotly_chart(fig_scat, use_container_width=True)
        elif thr_18 in filtered_df.columns and thr_21 in filtered_df.columns:
            pair_df = filtered_df.dropna(subset=[thr_18, thr_21])
            fig_scat = px.scatter(
                pair_df,
                x=thr_18,
                y=thr_21,
                hover_name="Region/Province" if "Region/Province" in pair_df.columns else None,
                color="Geographic_Level",
                title="Poverty Threshold (PhP): 2018 vs. 2021",
            )
            lo = float(min(pair_df[thr_18].min(), pair_df[thr_21].min()))
            hi = float(max(pair_df[thr_18].max(), pair_df[thr_21].max()))
            fig_scat.add_trace(
                go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="2018 = 2021 Line", line=dict(dash="dash", color="gray"))
            )
            st.plotly_chart(fig_scat, use_container_width=True)

    st.divider()
    s1, s2 = st.columns([1, 1.2])

    with s1:
        st.markdown("**Summary Statistics**")
        st.dataframe(filtered_df[numeric_cols].describe().T.round(2), use_container_width=True)

    with s2:
        st.markdown("**Correlation Matrix**")
        fig_corr = px.imshow(
            filtered_df[numeric_cols].corr(),
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            aspect="auto",
            title="Correlation Heatmap",
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    with st.expander("View & Download Filtered Dataset"):
        st.dataframe(filtered_df, use_container_width=True)
        st.download_button(
            label="Download Filtered CSV",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_poverty_2018_2021.csv",
            mime="text/csv",
        )

# --- Sidebar: Predictive & ML Setup ---
st.sidebar.divider()
st.sidebar.header("2. Predictive & ML Setup")

ml_scope = st.sidebar.radio(
    "Model Data Scope",
    options=["Provinces & Districts (Indent_Level = 4)", "All Filtered Rows"],
    index=0,
)
if ml_scope == "Provinces & Districts (Indent_Level = 4)" and "Indent_Level" in df.columns:
    ml_base = df[df["Indent_Level"] == 4].copy()
else:
    ml_base = filtered_df.copy()

default_target_idx = (
    numeric_cols.index("First Semester Poverty Incidence among Families 2021")
    if "First Semester Poverty Incidence among Families 2021" in numeric_cols
    else 0
)
target_col = st.sidebar.selectbox("Target Variable", options=numeric_cols, index=default_target_idx)

candidate_features = [c for c in numeric_cols if c != target_col]
default_features = [
    c
    for c in [
        "First Semester Per Capita Poverty Threshold (in PhP) 2018",
        "First Semester Per Capita Poverty Threshold (in PhP) 2021",
        "First Semester Poverty Incidence among Families 2018",
        "Coefficient of Variation 2018",
        "Coefficient of Variation 2021",
        "Standard Error 2018u",
        "Standard Error 2021",
    ]
    if c in candidate_features
] or candidate_features[:4]

selected_features = st.sidebar.multiselect("Predictor Features", options=candidate_features, default=default_features)

cutoff_mode = st.sidebar.radio(
    "High-Poverty Cutoff (for ROC & Classification)",
    options=["Median", "Mean", "18.0% (PH 2021)", "Custom"],
    horizontal=True,
)
if cutoff_mode == "Median":
    cutoff_val = float(ml_base[target_col].median())
elif cutoff_mode == "Mean":
    cutoff_val = float(ml_base[target_col].mean())
elif cutoff_mode == "18.0% (PH 2021)":
    cutoff_val = 18.0
else:
    cutoff_val = st.sidebar.number_input("Custom Cutoff", value=float(ml_base[target_col].median()))

test_size = st.sidebar.slider("Test Split (%)", min_value=15, max_value=40, value=25, step=5) / 100.0

ml_ready = False
ml_error = ""

if not selected_features:
    ml_error = "Select at least one predictor feature in the sidebar."
elif len(ml_base) < 12:
    ml_error = "Need at least 12 records to train and test machine learning models."
else:
    area_series = ml_base["Region/Province"] if "Region/Province" in ml_base.columns else pd.Series(ml_base.index.astype(str), index=ml_base.index)
    clean_ml = pd.concat([area_series.rename("Area"), ml_base[selected_features + [target_col]]], axis=1).dropna(subset=[target_col])

    X = clean_ml[selected_features]
    y_reg = clean_ml[target_col]
    y_cls = (y_reg >= cutoff_val).astype(int)

    if y_cls.nunique() < 2:
        ml_error = "The selected cutoff puts all rows into a single class. Adjust the cutoff so both classes (0 and 1) exist."
    else:
        try:
            X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test, areas_train, areas_test = train_test_split(
                X, y_cls, y_reg, clean_ml["Area"], test_size=test_size, random_state=42, stratify=y_cls
            )
        except ValueError:
            X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test, areas_train, areas_test = train_test_split(
                X, y_cls, y_reg, clean_ml["Area"], test_size=test_size, random_state=42
            )

        prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])

        classifiers = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        }
        regressors = {
            "Linear Regression": LinearRegression(),
            "Random Forest Regressor": RandomForestRegressor(n_estimators=150, random_state=42),
            "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
        }

        cls_rows = []
        trained_cls = {}
        roc_curves = {}

        for name, clf in classifiers.items():
            pipe = Pipeline([("prep", prep), ("model", clf)])
            pipe.fit(X_train, y_cls_train)
            preds = pipe.predict(X_test)
            probs = pipe.predict_proba(X_test)[:, 1]
            try:
                auc_val = roc_auc_score(y_cls_test, probs)
                fpr, tpr, _ = roc_curve(y_cls_test, probs)
                roc_curves[name] = (fpr, tpr, auc_val)
            except ValueError:
                auc_val = np.nan

            cls_rows.append(
                {
                    "Model": name,
                    "Accuracy": round(accuracy_score(y_cls_test, preds), 4),
                    "Precision": round(precision_score(y_cls_test, preds, zero_division=0), 4),
                    "Recall": round(recall_score(y_cls_test, preds, zero_division=0), 4),
                    "F1-Score": round(f1_score(y_cls_test, preds, zero_division=0), 4),
                    "ROC-AUC": round(auc_val, 4) if not np.isnan(auc_val) else None,
                }
            )
            trained_cls[name] = (pipe, preds, probs)

        reg_rows = []
        trained_reg = {}
        for name, reg in regressors.items():
            pipe = Pipeline([("prep", prep), ("model", reg)])
            pipe.fit(X_train, y_reg_train)
            preds = pipe.predict(X_test)
            reg_rows.append(
                {
                    "Model": name,
                    "R² Score": round(r2_score(y_reg_test, preds), 4),
                    "MAE": round(mean_absolute_error(y_reg_test, preds), 4),
                    "RMSE": round(np.sqrt(mean_squared_error(y_reg_test, preds)), 4),
                }
            )
            trained_reg[name] = (pipe, preds)

        ml_ready = True

# ==============================================================================
# 2. PREDICTIVE ANALYTICS
# ==============================================================================
with tab_pred:
    st.subheader("Predictive Analytics Simulator")
    if not ml_ready:
        st.warning(ml_error)
    else:
        st.info(
            f"Trained on **{len(X_train)}** rows and tested on **{len(X_test)}** rows | "
            f"High-Poverty Class Cutoff: `{target_col} >= {cutoff_val:,.2f}`"
        )
        p1, p2 = st.columns([1, 1.2])

        with p1:
            reg_model_name = st.selectbox("Regression Model", list(trained_reg.keys()))
            cls_model_name = st.selectbox("Classification Model", list(trained_cls.keys()))

            preset_name = st.selectbox(
                "Load Values from Area (optional)",
                options=["Custom"] + clean_ml["Area"].tolist(),
            )
            preset_row = clean_ml[clean_ml["Area"] == preset_name].iloc[0] if preset_name != "Custom" else None

            inputs = {}
            for feat in selected_features:
                init_val = float(preset_row[feat]) if preset_row is not None and pd.notna(preset_row[feat]) else float(X[feat].median())
                inputs[feat] = st.number_input(feat, value=init_val, key=f"p_in_{feat}")

            if st.button("Predict", type="primary"):
                in_df = pd.DataFrame([inputs])
                r_pipe, _ = trained_reg[reg_model_name]
                c_pipe, _, _ = trained_cls[cls_model_name]

                val_pred = r_pipe.predict(in_df)[0]
                cls_pred = c_pipe.predict(in_df)[0]
                prob_pred = c_pipe.predict_proba(in_df)[0][1]

                r_c1, r_c2 = st.columns(2)
                r_c1.metric(f"Predicted {target_col}", f"{val_pred:,.2f}")
                r_c2.metric(
                    "High-Poverty Probability",
                    f"{prob_pred * 100:.1f}%",
                    delta="High (1)" if cls_pred == 1 else "Low (0)",
                    delta_color="inverse",
                )

        with p2:
            _, test_pred_vals = trained_reg[reg_model_name]
            avp = pd.DataFrame({"Area": areas_test.values, "Actual": y_reg_test.values, "Predicted": test_pred_vals})
            fig_avp = px.scatter(avp, x="Actual", y="Predicted", hover_name="Area", title=f"Actual vs. Predicted ({reg_model_name})")
            lo = float(min(avp["Actual"].min(), avp["Predicted"].min()))
            hi = float(max(avp["Actual"].max(), avp["Predicted"].max()))
            fig_avp.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal Fit", line=dict(dash="dash", color="red")))
            st.plotly_chart(fig_avp, use_container_width=True)

# ==============================================================================
# 3. COMPARISON MATRIX
# ==============================================================================
with tab_comp:
    st.subheader("Model Comparison Matrix")
    if not ml_ready:
        st.warning(ml_error)
    else:
        st.markdown("### Classification Comparison Matrix")
        cls_matrix_df = pd.DataFrame(cls_rows).sort_values(by="F1-Score", ascending=False)
        st.dataframe(cls_matrix_df, use_container_width=True)

        melted = cls_matrix_df.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_comp = px.bar(melted, x="Model", y="Score", color="Metric", barmode="group", title="Classification Metrics by Model")
        fig_comp.update_yaxes(range=[0, 1.05])
        st.plotly_chart(fig_comp, use_container_width=True)

        st.divider()
        st.markdown("### Regression Comparison Matrix")
        reg_matrix_df = pd.DataFrame(reg_rows).sort_values(by="R² Score", ascending=False)
        st.dataframe(reg_matrix_df, use_container_width=True)

# ==============================================================================
# 4. ROC CURVE & CONFUSION MATRIX
# ==============================================================================
with tab_roc:
    st.subheader("ROC Curve & Confusion Matrix")
    if not ml_ready:
        st.warning(ml_error)
    else:
        roc_left, roc_right = st.columns([1.3, 1])

        with roc_left:
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline (AUC = 0.500)", line=dict(dash="dash", color="gray"))
            )
            for m_name, (fpr, tpr, auc_val) in roc_curves.items():
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{m_name} (AUC = {auc_val:.3f})"))
            fig_roc.update_layout(
                title="ROC Curve Comparison",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                xaxis=dict(range=[0, 1]),
                yaxis=dict(range=[0, 1.02]),
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        with roc_right:
            selected_cm_model = st.selectbox("Select Model for Confusion Matrix", list(trained_cls.keys()), key="cm_pick")
            _, cm_y_pred, _ = trained_cls[selected_cm_model]
            cm = confusion_matrix(y_cls_test, cm_y_pred, labels=[0, 1])
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Predicted Low (0)", "Predicted High (1)"],
                y=["Actual Low (0)", "Actual High (1)"],
                color_continuous_scale="Blues",
                title=f"Confusion Matrix — {selected_cm_model}",
            )
            fig_cm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_cm, use_container_width=True)
