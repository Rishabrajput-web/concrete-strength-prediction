import json
import os
import joblib
import pandas as pd
import streamlit as st
from train import add_features, load_data, main as train_main, TARGET

st.set_page_config(page_title="Concrete Strength Predictor", page_icon="🏗️", layout="wide")

@st.cache_resource
def load_model():
    # Train on first run (e.g. on Streamlit Cloud) or if the saved model
    # was built with an incompatible scikit-learn version.
    try:
        return joblib.load("model.joblib")
    except Exception:
        with st.spinner("Training model for the first time (about a minute)..."):
            train_main()
        return joblib.load("model.joblib")

@st.cache_data
def load_metrics():
    if not os.path.exists("metrics.json"):
        load_model()
    return json.load(open("metrics.json"))

@st.cache_data
def data():
    return load_data()

bundle = load_model()
metrics, df = load_metrics(), data()
model, features = bundle["model"], bundle["features"]
best = metrics["best_model"]
r = metrics["results"][best]

st.title("🏗️ Concrete Compressive Strength Predictor")
st.caption(f"{best} · Test R² = {r['r2']:.3f} · MAE = {r['mae']:.2f} MPa · RMSE = {r['rmse']:.2f} MPa")

tab_pred, tab_explore, tab_models = st.tabs(["Predict", "Explore data", "Model performance"])

with tab_pred:
    st.sidebar.header("Mix design (kg per m³)")
    inp = {
        "cement": st.sidebar.slider("Cement", 100.0, 550.0, 300.0, 1.0),
        "slag": st.sidebar.slider("Blast furnace slag", 0.0, 360.0, 70.0, 1.0),
        "fly_ash": st.sidebar.slider("Fly ash", 0.0, 200.0, 0.0, 1.0),
        "water": st.sidebar.slider("Water", 120.0, 250.0, 180.0, 1.0),
        "superplasticizer": st.sidebar.slider("Superplasticizer", 0.0, 33.0, 6.0, 0.1),
        "coarse_agg": st.sidebar.slider("Coarse aggregate", 800.0, 1150.0, 970.0, 1.0),
        "fine_agg": st.sidebar.slider("Fine aggregate", 590.0, 1000.0, 780.0, 1.0),
        "age": st.sidebar.slider("Age (days)", 1, 365, 28),
    }
    X = add_features(pd.DataFrame([inp]))[features]
    pred = float(model.predict(X)[0])
    wb = X["water_binder_ratio"].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted strength", f"{pred:.1f} MPa")
    c2.metric("Typical error (MAE)", f"± {r['mae']:.1f} MPa")
    c3.metric("Water/binder ratio", f"{wb:.2f}")

    grade = ("Below M15" if pred < 15 else "≈ M15–M20" if pred < 25 else "≈ M25–M30" if pred < 35
             else "≈ M35–M40" if pred < 45 else "≈ M45–M60" if pred < 65 else "High-strength (M65+)")
    st.info(f"Indicative grade: **{grade}** (28-day characteristic strength is lower than the mean predicted value).")

    st.subheader("Strength gain with age for this mix")
    ages = [1, 3, 7, 14, 28, 56, 90, 180, 365]
    curve = pd.DataFrame([{**inp, "age": a} for a in ages])
    curve["Predicted strength (MPa)"] = model.predict(add_features(curve)[features])
    st.line_chart(curve.set_index("age")["Predicted strength (MPa)"])

    if wb < 0.2 or wb > 1.0:
        st.warning("Water/binder ratio is outside the range the model was trained on; treat the result with caution.")

with tab_explore:
    st.subheader("Dataset (UCI Concrete Compressive Strength, de-duplicated)")
    st.write(f"{len(df)} samples · 8 inputs · target: compressive strength (MPa)")
    st.dataframe(df.describe().T, width="stretch")
    col = st.selectbox("Plot strength against", [c for c in df.columns if c != TARGET], index=7)
    st.scatter_chart(df, x=col, y=TARGET)
    st.subheader("Correlation with strength")
    st.bar_chart(df.corr()[TARGET].drop(TARGET).sort_values())

with tab_models:
    st.subheader("Model comparison (20% hold-out test set)")
    tbl = pd.DataFrame(metrics["results"]).T.rename(
        columns={"r2": "R² (test)", "mae": "MAE (MPa)", "rmse": "RMSE (MPa)", "cv_r2": "R² (5-fold CV)"})
    st.dataframe(tbl.style.format("{:.3f}"), width="stretch")
    if metrics["importances"]:
        st.subheader("Feature importance")
        st.bar_chart(pd.Series(metrics["importances"]).sort_values())
