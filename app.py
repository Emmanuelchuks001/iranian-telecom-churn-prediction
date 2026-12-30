
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. Application configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Telecom Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("Telecom Customer Churn Prediction")

st.write(
    "Estimate a telecom customer's likelihood of churning "
    "using a trained machine learning model."
)


# --------------------------------------------------
# 2. Load the saved machine learning model
# --------------------------------------------------

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "iranian_telecom_churn_model.pkl"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load the prediction model: {error}")
    st.stop()


# --------------------------------------------------
# 3. Define model settings and training ranges
# --------------------------------------------------

PREDICTION_THRESHOLD = 0.25

training_ranges = {
    "Call Failure": (0, 36),
    "Subscription Length": (3, 47),
    "Seconds of Use": (0, 17090),
    "Frequency of SMS": (0, 522),
    "Distinct Called Numbers": (0, 97),
    "Age": (15, 55)
}


# --------------------------------------------------
# 4. Collect customer information
# --------------------------------------------------

st.header("Customer Information")

with st.form("customer_input_form"):

    st.subheader("Usage and Subscription Details")

    call_failure = st.number_input(
        "Call Failure",
        min_value=0,
        value=5,
        step=1
    )

    subscription_length = st.number_input(
        "Subscription Length",
        min_value=0,
        value=24,
        step=1
    )

    seconds_of_use = st.number_input(
        "Seconds of Use",
        min_value=0,
        value=1200,
        step=1
    )

    frequency_of_sms = st.number_input(
        "Frequency of SMS",
        min_value=0,
        value=50,
        step=1
    )

    distinct_called_numbers = st.number_input(
        "Distinct Called Numbers",
        min_value=0,
        value=20,
        step=1
    )

    st.subheader("Customer Details")

    age = st.number_input(
        "Age",
        min_value=0,
        max_value=120,
        value=30,
        step=1
    )

    complains = st.selectbox(
        "Has the customer made a complaint?",
        options=[0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    charge_amount = st.selectbox(
        "Charge Amount",
        options=list(range(0, 11))
    )

    tariff_plan = st.selectbox(
        "Tariff Plan",
        options=[0, 1],
        format_func=lambda x: (
            "Pay-as-you-go" if x == 0
            else "Contractual"
        )
    )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )


# --------------------------------------------------
# 5. Generate prediction
# --------------------------------------------------

if submitted:

    # Arrange inputs using the model's feature names
    input_data = pd.DataFrame([{
        "Call Failure": call_failure,
        "Subscription Length": subscription_length,
        "Seconds of Use": seconds_of_use,
        "Frequency of SMS": frequency_of_sms,
        "Distinct Called Numbers": distinct_called_numbers,
        "Age": age,
        "Complains": complains,
        "Charge Amount": charge_amount,
        "Tariff Plan": tariff_plan
    }])

    # Check for numerical values outside training ranges
    out_of_range = []

    for feature, (minimum, maximum) in training_ranges.items():

        value = input_data.loc[0, feature]

        if value < minimum or value > maximum:
            out_of_range.append(
                f"{feature}: {value} "
                f"(training range: {minimum}–{maximum})"
            )

    if out_of_range:
        st.warning(
            "Some inputs are outside the model's observed "
            "training ranges. The model can still generate "
            "a prediction, but its reliability for these "
            "values has not been established."
        )

        for item in out_of_range:
            st.write(f"- {item}")

    # Obtain churn probability for class 1
    classes = list(model.classes_)

    if 1 not in classes:
        st.error("The loaded model does not contain churn class 1.")
        st.stop()

    churn_class_index = classes.index(1)

    churn_probability = model.predict_proba(
        input_data
    )[0, churn_class_index]

    # Apply the selected classification threshold
    churn_prediction = (
        churn_probability >= PREDICTION_THRESHOLD
    )

    st.divider()
    st.header("Prediction Results")

    st.metric(
        label="Predicted Churn Probability",
        value=f"{churn_probability:.2%}"
    )

    if churn_prediction:
        st.error(
            "Potential Churner: Flag for Retention Review"
        )

        st.write(
            "The predicted churn probability meets or "
            "exceeds the 25% classification threshold."
        )

    else:
        st.success(
            "Not Flagged as a Potential Churner"
        )

        st.write(
            "The predicted churn probability is below "
            "the 25% classification threshold."
        )

    st.caption(
        "This is a model-based estimate, not a guarantee "
        "of future customer behaviour."
    )
