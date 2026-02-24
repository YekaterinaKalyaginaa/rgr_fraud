import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier

from src.common import FEATURE_COLS, ROOT, TARGET_COL


st.set_page_config(page_title="Inference", layout="wide")
st.title("Inference — Fraud classification")

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


@st.cache_data(show_spinner=False)
def load_registry():
    p = MODELS_DIR / "registry.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_joblib_model(path: str):
    return joblib.load(ROOT / path)


@st.cache_resource(show_spinner=False)
def load_preprocess(path: str):
    return joblib.load(ROOT / path)


@st.cache_resource(show_spinner=False)
def load_catboost(path: str):
    m = CatBoostClassifier()
    m.load_model(str(ROOT / path))
    return m


registry = load_registry()
if not registry:
    st.error("Models not found. Run: python -m src.train_models")
    st.stop()

# Покажем метрики (если есть)
metrics_path = REPORTS_DIR / "metrics.csv"
if metrics_path.exists():
    st.caption("Metrics (F1) from reports/metrics.csv")
    st.dataframe(pd.read_csv(metrics_path), use_container_width=True, hide_index=True)

st.sidebar.header("Model settings")
model_name = st.sidebar.selectbox(
    "Choose model",
    [m["display_name"] for m in registry],
)
threshold = st.sidebar.slider("Fraud threshold", 0.05, 0.95, 0.50, 0.01)

chosen = next(m for m in registry if m["display_name"] == model_name)
st.sidebar.metric("F1 (test)", f'{chosen.get("f1", 0):.4f}')


def predict_proba(df_in: pd.DataFrame) -> np.ndarray:
    if chosen["kind"] == "sklearn_joblib":
        model = load_joblib_model(chosen["path"])
        # Pipeline -> predict_proba exists
        return model.predict_proba(df_in)[:, 1]
    elif chosen["kind"] == "catboost":
        prep = load_preprocess(chosen["preprocess_path"])
        model = load_catboost(chosen["path"])
        X = prep.transform(df_in)
        return model.predict_proba(X)[:, 1]
    else:
        raise ValueError("Unknown model kind")


tab1, tab2 = st.tabs(["Single input", "CSV batch"])

with tab1:
    st.subheader("Single input prediction")

    c1, c2 = st.columns(2, gap="large")

    with c1:
        distance_from_home = st.number_input("distance_from_home", 0.0, value=10.0, step=0.1)
        distance_from_last_transaction = st.number_input("distance_from_last_transaction", 0.0, value=0.5, step=0.01)
        ratio = st.number_input("ratio_to_median_purchase_price", 0.0, value=1.2, step=0.01)
        repeat_retailer = st.selectbox("repeat_retailer (0/1)", [0, 1], index=1)

    with c2:
        used_chip = st.selectbox("used_chip (0/1)", [0, 1], index=1)
        used_pin_number = st.selectbox("used_pin_number (0/1)", [0, 1], index=0)
        online_order = st.selectbox("online_order (0/1)", [0, 1], index=0)

    input_df = pd.DataFrame([{
        "distance_from_home": float(distance_from_home),
        "distance_from_last_transaction": float(distance_from_last_transaction),
        "ratio_to_median_purchase_price": float(ratio),
        "repeat_retailer": float(repeat_retailer),
        "used_chip": float(used_chip),
        "used_pin_number": float(used_pin_number),
        "online_order": float(online_order),
    }], columns=FEATURE_COLS)

    if st.button("Predict", type="primary"):
        p = float(predict_proba(input_df)[0])
        pred = int(p >= threshold)

        st.write("Input:")
        st.dataframe(input_df, use_container_width=True, hide_index=True)

        if pred == 1:
            st.error(f"Fraud probability: **{p:.3f}** → FRAUD (1) at threshold {threshold:.2f}")
        else:
            st.success(f"Fraud probability: **{p:.3f}** → NOT FRAUD (0) at threshold {threshold:.2f}")

with tab2:
    st.subheader("CSV batch prediction")

    st.write("CSV must contain these columns:")
    st.code(", ".join(FEATURE_COLS))

    file = st.file_uploader("Upload CSV", type=["csv"])
    if file is not None:
        df_up = pd.read_csv(file)

        # если вдруг target есть — уберём
        if TARGET_COL in df_up.columns:
            df_up = df_up.drop(columns=[TARGET_COL])

        missing = [c for c in FEATURE_COLS if c not in df_up.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
            st.stop()

        df_up = df_up[FEATURE_COLS]
        proba = predict_proba(df_up)

        out = df_up.copy()
        out["proba_fraud"] = proba
        out["pred_fraud"] = (out["proba_fraud"] >= threshold).astype(int)

        st.dataframe(out.head(50), use_container_width=True)

        st.download_button(
            "Download result CSV",
            data=out.to_csv(index=False).encode("utf-8"),
            file_name="fraud_predictions.csv",
            mime="text/csv",
        )