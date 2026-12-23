from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_insulin_classifier.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.joblib"

st.set_page_config(
    page_title="Insulin Level Classifier",
    page_icon="🧪",
    layout="centered",
)

st.title("Insulin Dosage Level Classification")
st.caption("Machine Learning Course Project | HUPA-UCM Diabetes Dataset")

st.warning(
    "Academic demonstration only. This model classifies historical records into "
    "experimental dataset categories. It is NOT clinically validated and must "
    "never be used to calculate, recommend, or change insulin doses."
)

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    metadata = joblib.load(METADATA_PATH)
    return model, metadata

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.error(
        "Model files are missing. Make sure the models folder contains "
        "best_insulin_classifier.joblib and model_metadata.joblib."
    )
    st.stop()

try:
    model, metadata = load_artifacts()
except Exception as exc:
    st.error(f"Could not load the saved model: {exc}")
    st.stop()

st.subheader("Enter historical-record features")
st.write(
    "The values below are model inputs for a coursework demonstration. "
    "They are not a request for, or recommendation of, an insulin dose."
)

with st.form("prediction_form"):
    left, right = st.columns(2)

    with left:
        glucose = st.number_input("Glucose", min_value=0.0, value=120.0, step=1.0)
        calories = st.number_input("Calories", min_value=0.0, value=8.8, step=0.5)
        heart_rate = st.number_input("Heart rate", min_value=0.0, value=77.0, step=1.0)
        steps = st.number_input("Steps", min_value=0.0, value=31.0, step=1.0)
        basal_rate = st.number_input("Basal rate", min_value=0.0, value=0.04, step=0.005, format="%.4f")

    with right:
        carb_input = st.number_input(
            "Carbohydrate input (dataset units)",
            min_value=0.0,
            value=0.0,
            step=0.1,
        )
        hour = st.slider("Hour of day", 0, 23, 12)
        day_of_week = st.selectbox(
            "Day of week",
            options=list(range(7)),
            format_func=lambda x: [
                "Monday", "Tuesday", "Wednesday", "Thursday",
                "Friday", "Saturday", "Sunday"
            ][x],
        )
        time_of_day = st.selectbox(
            "Time of day",
            ["Night", "Morning", "Afternoon", "Evening"],
            index=2,
        )

    submitted = st.form_submit_button("Classify historical record", type="primary")

if submitted:
    row = pd.DataFrame([{
        "glucose": glucose,
        "calories": calories,
        "heart_rate": heart_rate,
        "steps": steps,
        "basal_rate": basal_rate,
        "carb_input": carb_input,
        "hour": hour,
        "day_of_week": day_of_week,
        "time_of_day": time_of_day,
    }])

    try:
        predicted_class = model.predict(row)[0]
        st.subheader("Predicted experimental class")
        st.success(str(predicted_class))

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(row)[0]
            class_names = model.named_steps["model"].classes_
            probability_table = pd.DataFrame({
                "Class": class_names,
                "Model score": probabilities,
            }).sort_values("Model score", ascending=False)
            st.write("Model class scores (not medical confidence):")
            st.bar_chart(probability_table.set_index("Class"))
            st.dataframe(
                probability_table.style.format({"Model score": "{:.2%}"}),
                use_container_width=True,
                hide_index=True,
            )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

st.divider()
st.caption(
    "The labels None / Low / Medium / High were created using training-data "
    "percentiles. They are experimental labels, not clinical dosage ranges."
)
