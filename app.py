from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Mumbai AQI Predictor",
    page_icon="🌫️",
    layout="wide",
)

MODELS_DIR = Path(__file__).parent / "models"
IMAGES_DIR = Path(__file__).parent / "images"

CATEGORY_STYLE = {
    "Good": ("#2E7D32", "Air quality is satisfactory with minimal health risk."),
    "Moderate": ("#F9A825", "Acceptable air quality; sensitive individuals should monitor symptoms."),
    "Unhealthy_Sensitive": ("#EF6C00", "Sensitive groups (asthma, elderly, children) should limit prolonged outdoor exertion."),
    "Unhealthy": ("#C62828", "Everyone may begin to experience health effects; reduce outdoor activity."),
    "Very_Unhealthy": ("#6A1B9A", "Health alert: elevated risk for everyone; avoid strenuous outdoor activity."),
    "Hazardous": ("#4A148C", "Emergency conditions: remain indoors and use air filtration if available."),
}


@st.cache_resource
def load_artifacts():
    reg = joblib.load(MODELS_DIR / "xgb_regressor.joblib")
    clf = joblib.load(MODELS_DIR / "xgb_classifier.joblib")
    meta = joblib.load(MODELS_DIR / "metadata.joblib")
    return reg, clf, meta


def infer_ohe_default(preset_row: dict, group_info: dict) -> str:
    prefix = group_info["prefix"]
    for col in group_info["cols"]:
        if preset_row.get(col, 0) >= 0.5:
            return col.removeprefix(prefix)
    return "Other / Baseline"


reg_model, clf_model, meta = load_artifacts()
metrics = meta["metrics"]
labels = list(meta["aqi_map"].keys())

st.title("Mumbai AQI Prediction Dashboard")
st.caption("Dual XGBoost pipeline predicting continuous US AQI (`XGBRegressor`) and 6-tier hazard categories (`XGBClassifier` + SMOTE).")

# Top KPI strip
k1, k2, k3, k4 = st.columns(4)
k1.metric("Regressor R²", f"{metrics['r2'] * 100:.2f}%")
k2.metric("Regressor MAE", f"{metrics['mae']:.2f} pts")
k3.metric("Classifier Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
k4.metric("Macro Recall / F1", f"{metrics['macro_recall'] * 100:.1f}% / {metrics['macro_f1'] * 100:.1f}%")

tab_predict, tab_eval, tab_about, tab_charts = st.tabs(
    ["Live Predictor", "Model Benchmarks", "Pipeline & Params", "Iteration Charts"]
)

# ==================== TAB 1: LIVE PREDICTOR ====================
with tab_predict:
    preset_name = st.selectbox(
        "Load a sample Mumbai reading",
        options=list(meta["presets"].keys()),
        help="Prefills the form with real test-set rows or dataset medians.",
    )
    preset_row = meta["presets"][preset_name]

    with st.form("aqi_inference_form"):
        st.subheader("Environmental & Temporal Inputs")

        # 1. Categorical one-hot groups as clean dropdowns
        ohe_selections = {}
        ohe_groups = meta["ohe_groups"]
        if ohe_groups:
            cat_cols = st.columns(len(ohe_groups))
            for idx, (group_name, info) in enumerate(ohe_groups.items()):
                prefix = info["prefix"]
                options = [c.removeprefix(prefix) for c in info["cols"]]
                if info["has_baseline"]:
                    options = ["Other / Baseline"] + options
                default_opt = infer_ohe_default(preset_row, info)
                default_idx = options.index(default_opt) if default_opt in options else 0
                ohe_selections[group_name] = cat_cols[idx].selectbox(
                    group_name.replace("_", " "),
                    options=options,
                    index=default_idx,
                    key=f"{preset_name}_ohe_{group_name}",
                )

        st.divider()

        # 2. Numeric inputs arranged in a 3-column grid
        numeric_inputs = {}
        num_items = list(meta["numeric_stats"].items())
        grid_cols = st.columns(3)
        for idx, (col_name, stats) in enumerate(num_items):
            col_ui = grid_cols[idx % 3]
            raw_default = preset_row.get(col_name, stats["median"])
            if stats["is_int"]:
                lo = int(stats["min"])
                hi = int(stats["max"]) if int(stats["max"]) > lo else lo + 1
                val = int(round(min(max(raw_default, lo), hi)))
                numeric_inputs[col_name] = col_ui.number_input(
                    col_name.replace("_", " "),
                    min_value=lo,
                    max_value=hi,
                    value=val,
                    step=1,
                    key=f"{preset_name}_num_{col_name}",
                )
            else:
                lo = float(stats["min"])
                hi = float(stats["max"]) if float(stats["max"]) > lo else lo + 1.0
                val = float(min(max(raw_default, lo), hi))
                numeric_inputs[col_name] = col_ui.number_input(
                    col_name.replace("_", " "),
                    min_value=lo,
                    max_value=hi,
                    value=val,
                    format="%.2f",
                    key=f"{preset_name}_num_{col_name}",
                )

        submitted = st.form_submit_button("Predict AQI", type="primary")

    if submitted:
        row = {col: 0.0 for col in meta["feature_cols"]}
        row.update(numeric_inputs)
        for group_name, selected in ohe_selections.items():
            info = ohe_groups[group_name]
            if selected != "Other / Baseline":
                row[f"{info['prefix']}{selected}"] = 1.0

        input_df = pd.DataFrame([row])[meta["feature_cols"]]

        pred_aqi = float(reg_model.predict(input_df)[0])
        pred_cls_id = int(clf_model.predict(input_df)[0])
        pred_label = meta["inv_aqi_map"][pred_cls_id]
        probs = clf_model.predict_proba(input_df)[0]

        color, advisory = CATEGORY_STYLE[pred_label]

        res_left, res_right = st.columns([1, 1.3])
        with res_left:
            st.markdown(
                f"""
                <div style="padding:1.2rem; border-radius:0.6rem; border-left:6px solid {color}; background-color:rgba(128,128,128,0.1);">
                    <div style="font-size:0.9rem; opacity:0.8;">Predicted Category</div>
                    <div style="font-size:1.8rem; font-weight:700; color:{color};">{pred_label.replace('_', ' ')}</div>
                    <div style="font-size:1.1rem; margin-top:0.4rem;">Estimated US AQI: <strong>{pred_aqi:.1f}</strong></div>
                    <div style="font-size:0.9rem; margin-top:0.5rem;">{advisory}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with res_right:
            prob_df = pd.DataFrame(
                {"Category": [lbl.replace("_", " ") for lbl in labels], "Probability": probs}
            ).set_index("Category")
            st.caption("Classifier Class Probabilities")
            st.bar_chart(prob_df)

# ==================== TAB 2: MODEL BENCHMARKS ====================
with tab_eval:
    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader(f"Confusion Matrix (n = {metrics['test_size']:,})")
        fig_cm, ax_cm = plt.subplots(figsize=(6.5, 5))
        sns.heatmap(
            metrics["cm"],
            annot=True,
            fmt="d",
            cmap="coolwarm",
            xticklabels=[lbl.replace("_", "\n") for lbl in labels],
            yticklabels=[lbl.replace("_", " ") for lbl in labels],
            ax=ax_cm,
        )
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")
        plt.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with c_right:
        st.subheader("Top 12 Feature Importances")
        model_choice = st.radio(
            "Select model",
            ["XGBRegressor (US_AQI)", "XGBClassifier (AQI_Category)"],
            horizontal=True,
        )
        imp_dict = (
            meta["reg_importance"]
            if model_choice.startswith("XGBRegressor")
            else meta["clf_importance"]
        )
        top_imp = (
            pd.Series(imp_dict)
            .sort_values(ascending=False)
            .head(12)
            .sort_values(ascending=True)
        )
        fig_imp, ax_imp = plt.subplots(figsize=(6.5, 5))
        top_imp.plot(kind="barh", ax=ax_imp, color="#1f77b4")
        ax_imp.set_xlabel("Gain / Importance")
        plt.tight_layout()
        st.pyplot(fig_imp)
        plt.close(fig_imp)

# ==================== TAB 3: PIPELINE & PARAMS ====================
with tab_about:
    st.subheader("Locked Hyperparameters")
    params_df = pd.DataFrame(
        {
            "Parameter": [
                "n_estimators", "learning_rate", "max_depth", "min_child_weight",
                "subsample", "colsample_bytree", "gamma", "reg_alpha", "reg_lambda",
            ],
            "XGBRegressor": [200, 0.1, 8, 5, 0.9, 1.0, 0, 0.1, 0.1],
            "XGBClassifier": [150, 0.2, 8, 5, 1.0, 1.0, 0.05, 0.1, 0.1],
        }
    )
    st.table(params_df)

    st.subheader("Data & Leakage Controls")
    st.markdown(
        """
        * **Localization**: Filtered to Mumbai (`29,035` usable rows after dropping 5 rows with null targets).
        * **Leakage Removal**: Dropped all derived US/EU AQI sub-indices (`US_AQI_PM25`, `EU_AQI`, `PM25_Category_India`, etc.) so predictions rely strictly on raw pollutant and weather signals.
        * **Class Imbalance**: SMOTE scoped inside `ImbPipeline` during 5-fold CV hyperparameter search and applied strictly to the classifier's training split for final training; regression trained directly on raw `US_AQI`.
        """
    )
    
# ==================== TAB 4: ITERATION CHARTS ====================

with tab_charts:
    st.divider()
    st.subheader("Iteration Benchmarks (Decision Tree → Random Forest → XGBoost)")

    chart_sets = {
        "Classification (Accuracy / Recall / F1)": (
            "01-Model-Comparison(CLF)-Bar.png",
            "02-Model-Comparison(CLF)-Line.png",
        ),
        "Regression (R² Score)": (
            "03-Model-Comparison(Reg)-Bar.png",
            "04-Model-Comparison(Reg)-Line.png",
        ),
        "Regression (MAE)": (
            "05-Model-Comparison(MAE)-Bar.png",
            "06-Model-Comparison(MAE)-Line.png",
        ),
    }

    selected_set = st.radio(
        "Select comparison group",
        options=list(chart_sets.keys()),
        horizontal=True,
    )
    bar_file, line_file = chart_sets[selected_set]

    col_bar, col_line = st.columns(2)
    with col_bar:
        bar_path = IMAGES_DIR / bar_file
        if bar_path.exists():
            st.image(bar_path, caption="Bar Comparison", width="stretch")
        else:
            st.warning(f"Missing image: {bar_file}")

    with col_line:
        line_path = IMAGES_DIR / line_file
        if line_path.exists():
            st.image(line_path, caption="Progression Trend", width="stretch")
        else:
            st.warning(f"Missing image: {line_file}")