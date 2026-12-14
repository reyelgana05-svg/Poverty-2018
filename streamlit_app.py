import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Classification models (for Comparison Matrix & ROC Curve)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

# Regression models (for continuous numeric forecasting)
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Metrics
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

# Page configuration
st.set_page_config(
    page_title="Poverty Analytics & ML Dashboard (2018–2021)",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Poverty Descriptive & Predictive Analytics (2018–2021)")
st.markdown(
    "Explore regional and annual poverty trends (**Descriptive Analytics**) and evaluate machine learning models "
    "(**Predictive Analytics, Comparison Matrix & ROC Curves**)."
)

# Cache data loading
@st.cache_data
def load_data(file_path):
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()
    return df


DATA_FILE = "poverty_2018_2021.csv"

try:
    df = load_data(DATA_FILE)
except FileNotFoundError:
    st.error(
        f"Dataset `{DATA_FILE}` not found. Please ensure it is uploaded to the root of your GitHub repository."
    )
    st.stop()

# --- Sidebar Filters ---
st.sidebar.header("1. Data Filters")

numeric_cols = df.select_dtypes(include="number").columns.tolist()
categorical_cols = df.select_dtypes(exclude="number").columns.tolist()

if not numeric_cols:
    st.warning("No numeric columns detected in the dataset.")
    st.stop()

filtered_df = df.copy()

if "Year" in df.columns:
    years = sorted(df["Year"].dropna().unique())
    selected_years = st.sidebar.multiselect("Select Year(s)", years, default=years)
    if selected_years:
        filtered_df = filtered_df[filtered_df["Year"].isin(selected_years)]

if categorical_cols:
    group_col = st.sidebar.selectbox("Category / Location Column", categorical_cols, index=0)
    unique_groups = sorted(filtered_df[group_col].dropna().unique())
    selected_groups = st.sidebar.multiselect(
        f"Filter by {group_col}",
        unique_groups,
        default=unique_groups[:10] if len(unique_groups) > 10 else unique_groups,
    )
    if selected_groups:
        filtered_df = filtered_df[filtered_df[group_col].isin(selected_groups)]
else:
    group_col = None

metric_col = st.sidebar.selectbox("Primary Indicator / Metric", numeric_cols, index=0)

if filtered_df.empty:
    st.warning("No records match your current filter selection. Adjust your sidebar filters.")
    st.stop()

# --- Main Tabs ---
tab_desc, tab_pred, tab_comp, tab_roc = st.tabs(
    [
        "📈 Descriptive Analytics",
        "🤖 Predictive Analytics",
        "📋 Model Comparison Matrix",
        "🎯 ROC Curve & Confusion Matrix",
    ]
)

# ==============================================================================
# TAB 1: DESCRIPTIVE ANALYTICS
# ==============================================================================
with tab_desc:
    st.subheader("Key Summary Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{len(filtered_df):,}")
    col2.metric(f"Mean {metric_col}", f"{filtered_df[metric_col].mean():,.2f}")
    col3.metric(f"Median {metric_col}", f"{filtered_df[metric_col].median():,.2f}")
    col4.metric(f"Max {metric_col}", f"{filtered_df[metric_col].max():,.2f}")

    st.divider()

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown(f"**{metric_col} Comparison**")
        if group_col:
            fig_bar = px.bar(
                filtered_df,
                x=group_col,
                y=metric_col,
                color="Year" if "Year" in filtered_df.columns else None,
                barmode="group",
                title=f"{metric_col} by {group_col}",
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    with chart_col2:
        st.markdown("**Trend / Distribution Overview**")
        if "Year" in filtered_df.columns and group_col:
            fig_line = px.line(
                filtered_df,
                x="Year",
                y=metric_col,
                color=group_col,
                markers=True,
                title=f"{metric_col} Trend (2018–2021)",
            )
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            fig_hist = px.histogram(
                filtered_df,
                x=metric_col,
                nbins=20,
                title=f"Distribution of {metric_col}",
            )
            st.plotly_chart(fig_hist, use_container_width=True)

    # Summary Statistics Table & Correlation Heatmap
    stat_col1, stat_col2 = st.columns(2)
    with stat_col1:
        st.markdown("**Descriptive Statistics Summary**")
        st.dataframe(filtered_df.describe().T, use_container_width=True)

    with stat_col2:
        if len(numeric_cols) > 1:
            st.markdown("**Feature Correlation Matrix**")
            corr = filtered_df[numeric_cols].corr()
            fig_corr = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                title="Correlation Heatmap",
            )
            st.plotly_chart(fig_corr, use_container_width=True)

    with st.expander("View & Download Filtered Dataset"):
        st.dataframe(filtered_df, use_container_width=True)
        csv_export = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered CSV",
            data=csv_export,
            file_name="filtered_poverty_2018_2021.csv",
            mime="text/csv",
        )

# ==============================================================================
# SHARED ML PIPELINE SETUP (Used by Predictive, Comparison Matrix & ROC Tabs)
# ==============================================================================
st.sidebar.divider()
st.sidebar.header("2. Machine Learning Setup")

target_col = st.sidebar.selectbox(
    "Target Column to Predict",
    options=numeric_cols,
    index=0,
    help="Select the numeric poverty indicator you want to classify/predict.",
)

available_features = [c for c in df.columns if c != target_col]
selected_features = st.sidebar.multiselect(
    "Input Features (Predictors)",
    options=available_features,
    default=available_features,
)

threshold_mode = st.sidebar.radio(
    "Classification Threshold (High vs. Low Poverty)",
    options=["Median", "Mean", "Custom Value"],
    horizontal=True,
)

if threshold_mode == "Median":
    threshold_val = float(df[target_col].median())
elif threshold_mode == "Mean":
    threshold_val = float(df[target_col].mean())
else:
    threshold_val = st.sidebar.number_input(
        "Custom Threshold Value",
        value=float(df[target_col].median()),
    )

test_size = st.sidebar.slider("Test Split Size (%)", min_value=10, max_value=40, value=20, step=5) / 100.0


def build_preprocessor(X: pd.DataFrame):
    num_feats = X.select_dtypes(include="number").columns.tolist()
    cat_feats = X.select_dtypes(exclude="number").columns.tolist()

    transformers = []
    if num_feats:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_feats,
            )
        )
    if cat_feats:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_feats,
            )
        )
    return ColumnTransformer(transformers=transformers)


ml_ready = False
ml_error = ""

if not selected_features:
    ml_error = "Please select at least one input feature in the sidebar."
elif len(df) < 10:
    ml_error = "Dataset has too few rows (minimum 10 required) to train and evaluate models."
else:
    model_df = df[selected_features + [target_col]].dropna(subset=[target_col]).copy()
    X = model_df[selected_features]
    y_reg = model_df[target_col]
    y_cls = (y_reg >= threshold_val).astype(int)

    if y_cls.nunique() < 2:
        ml_error = (
            f"The threshold ({threshold_val:.2f}) puts all records into a single class. "
            "Adjust the threshold in the sidebar so both High (1) and Low (0) classes exist."
        )
    else:
        try:
            X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
                X,
                y_cls,
                y_reg,
                test_size=test_size,
                random_state=42,
                stratify=y_cls,
            )
        except ValueError:
            X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
                X,
                y_cls,
                y_reg,
                test_size=test_size,
                random_state=42,
            )

        classifiers = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        }

        regressors = {
            "Linear Regression": LinearRegression(),
            "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42),
            "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
        }

        cls_results = []
        trained_cls_pipelines = {}
        roc_data = {}

        for name, clf in classifiers.items():
            pipe = Pipeline([("prep", build_preprocessor(X)), ("model", clf)])
            pipe.fit(X_train, y_cls_train)
            preds = pipe.predict(X_test)
            probs = pipe.predict_proba(X_test)[:, 1]

            acc = accuracy_score(y_cls_test, preds)
            prec = precision_score(y_cls_test, preds, zero_division=0)
            rec = recall_score(y_cls_test, preds, zero_division=0)
            f1 = f1_score(y_cls_test, preds, zero_division=0)
            try:
                auc = roc_auc_score(y_cls_test, probs)
                fpr, tpr, _ = roc_curve(y_cls_test, probs)
                roc_data[name] = (fpr, tpr, auc)
            except ValueError:
                auc = np.nan

            cls_results.append(
                {
                    "Model": name,
                    "Accuracy": round(acc, 4),
                    "Precision": round(prec, 4),
                    "Recall": round(rec, 4),
                    "F1-Score": round(f1, 4),
                    "ROC-AUC": round(auc, 4) if not np.isnan(auc) else None,
                }
            )
            trained_cls_pipelines[name] = (pipe, preds, probs)

        reg_results = []
        trained_reg_pipelines = {}
        for name, reg in regressors.items():
            pipe = Pipeline([("prep", build_preprocessor(X)), ("model", reg)])
            pipe.fit(X_train, y_reg_train)
            preds = pipe.predict(X_test)
            reg_results.append(
                {
                    "Model": name,
                    "R² Score": round(r2_score(y_reg_test, preds), 4),
                    "MAE": round(mean_absolute_error(y_reg_test, preds), 4),
                    "RMSE": round(np.sqrt(mean_squared_error(y_reg_test, preds)), 4),
                }
            )
            trained_reg_pipelines[name] = (pipe, preds)

        ml_ready = True

# ==============================================================================
# TAB 2: PREDICTIVE ANALYTICS (Interactive Scenario Simulator + Actual vs Pred)
# ==============================================================================
with tab_pred:
    st.subheader("Interactive Poverty Prediction Simulator")
    if not ml_ready:
        st.warning(ml_error)
    else:
        st.info(
            f"**Binary Target Definition:** `High {target_col}` (1) if `{target_col} >= {threshold_val:,.2f}`, "
            f"otherwise `Low {target_col}` (0)."
        )

        p_col1, p_col2 = st.columns([1, 1])

        with p_col1:
            st.markdown("**Enter Feature Values to Predict**")
            selected_reg_name = st.selectbox("Regression Model (Exact Value)", list(trained_reg_pipelines.keys()))
            selected_cls_name = st.selectbox("Classification Model (Risk Level)", list(trained_cls_pipelines.keys()))

            input_data = {}
            for feat in selected_features:
                if pd.api.types.is_numeric_dtype(df[feat]):
                    default_v = float(df[feat].median())
                    input_data[feat] = st.number_input(f"{feat}", value=default_v, key=f"pred_{feat}")
                else:
                    opts = sorted(df[feat].dropna().unique().tolist())
                    input_data[feat] = st.selectbox(f"{feat}", options=opts, key=f"pred_{feat}")

            if st.button("Run Prediction", type="primary"):
                input_df = pd.DataFrame([input_data])
                reg_pipe, _ = trained_reg_pipelines[selected_reg_name]
                cls_pipe, _, _ = trained_cls_pipelines[selected_cls_name]

                pred_value = reg_pipe.predict(input_df)[0]
                pred_class = cls_pipe.predict(input_df)[0]
                pred_prob = cls_pipe.predict_proba(input_df)[0][1]

                res_c1, res_c2 = st.columns(2)
                res_c1.metric(f"Predicted {target_col}", f"{pred_value:,.2f}")
                res_c2.metric(
                    "High-Poverty Risk Probability",
                    f"{pred_prob * 100:.1f}%",
                    delta="High Risk" if pred_class == 1 else "Low Risk",
                    delta_color="inverse",
                )

        with p_col2:
            st.markdown("**Actual vs. Predicted Values (Test Set)**")
            _, test_reg_preds = trained_reg_pipelines[selected_reg_name]
            eval_df = pd.DataFrame(
                {
                    "Actual": y_reg_test.values,
                    "Predicted": test_reg_preds,
                }
            )
            fig_avp = px.scatter(
                eval_df,
                x="Actual",
                y="Predicted",
                title=f"Actual vs. Predicted {target_col} ({selected_reg_name})",
            )
            min_v = min(eval_df["Actual"].min(), eval_df["Predicted"].min())
            max_v = max(eval_df["Actual"].max(), eval_df["Predicted"].max())
            fig_avp.add_trace(
                go.Scatter(
                    x=[min_v, max_v],
                    y=[min_v, max_v],
                    mode="lines",
                    name="Ideal Fit",
                    line=dict(dash="dash", color="red"),
                )
            )
            st.plotly_chart(fig_avp, use_container_width=True)

# ==============================================================================
# TAB 3: MODEL COMPARISON MATRIX
# ==============================================================================
with tab_comp:
    st.subheader("Model Comparison Matrix")
    if not ml_ready:
        st.warning(ml_error)
    else:
        st.markdown("### 1. Classification Models Comparison Matrix")
        cls_comp_df = pd.DataFrame(cls_results).sort_values(by="F1-Score", ascending=False)
        st.dataframe(
            cls_comp_df.style.highlight_max(
                subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                color="#1f77b4",
            ),
            use_container_width=True,
        )

        # Grouped bar chart comparing classification metrics across models
        melted_cls = cls_comp_df.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_cls_comp = px.bar(
            melted_cls,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Classification Performance Comparison Across Models",
        )
        fig_cls_comp.update_yaxes(range=[0, 1.05])
        st.plotly_chart(fig_cls_comp, use_container_width=True)

        st.divider()

        st.markdown("### 2. Regression Models Comparison Matrix")
        reg_comp_df = pd.DataFrame(reg_results).sort_values(by="R² Score", ascending=False)
        st.dataframe(
            reg_comp_df.style.highlight_max(subset=["R² Score"], color="#1f77b4").highlight_min(
                subset=["MAE", "RMSE"], color="#1f77b4"
            ),
            use_container_width=True,
        )

# ==============================================================================
# TAB 4: ROC CURVE & CONFUSION MATRIX
# ==============================================================================
with tab_roc:
    st.subheader("ROC Curve & Confusion Matrix")
    if not ml_ready:
        st.warning(ml_error)
    else:
        roc_col1, roc_col2 = st.columns([1.3, 1])

        with roc_col1:
            st.markdown("**Receiver Operating Characteristic (ROC) Curve**")
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Baseline (AUC = 0.50)",
                    line=dict(dash="dash", color="gray"),
                )
            )

            for model_name, (fpr, tpr, auc_score) in roc_data.items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=fpr,
                        y=tpr,
                        mode="lines",
                        name=f"{model_name} (AUC = {auc_score:.3f})",
                    )
                )

            fig_roc.update_layout(
                title="Multi-Model ROC Curve Comparison",
                xaxis_title="False Positive Rate (1 - Specificity)",
                yaxis_title="True Positive Rate (Sensitivity / Recall)",
                xaxis=dict(range=[0, 1]),
                yaxis=dict(range=[0, 1.02]),
                legend=dict(x=0.45, y=0.05),
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        with roc_col2:
            st.markdown("**Confusion Matrix**")
            cm_model = st.selectbox(
                "Select Model for Confusion Matrix",
                options=list(trained_cls_pipelines.keys()),
                key="cm_model_select",
            )
            _, cm_preds, _ = trained_cls_pipelines[cm_model]
            cm = confusion_matrix(y_cls_test, cm_preds, labels=[0, 1])

            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Predicted Low (0)", "Predicted High (1)"],
                y=["Actual Low (0)", "Actual High (1)"],
                color_continuous_scale="Blues",
                title=f"Confusion Matrix — {cm_model}",
            )
            fig_cm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_cm, use_container_width=True)
