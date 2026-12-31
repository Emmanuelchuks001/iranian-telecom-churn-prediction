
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
# 4. Select prediction mode
# --------------------------------------------------

prediction_mode = st.radio(
    "Choose prediction type:",
    options=["Single Customer", "Batch Prediction"],
    horizontal=True
)


if prediction_mode == "Single Customer":

    # --------------------------------------------------
    # 5. Collect customer information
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
    # 6. Generate single customer prediction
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




elif prediction_mode == "Batch Prediction":

    st.header("Batch Customer Prediction")

    st.write(
        "Upload a CSV file containing multiple customer records "
        "to generate churn predictions for all customers."
    )

    uploaded_file = st.file_uploader(
        "Upload customer CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        # --------------------------------------------------
        # 1. Read the uploaded dataset
        # --------------------------------------------------

        try:
            customers = pd.read_csv(uploaded_file)

        except Exception as error:
            st.error(
                f"Unable to read the uploaded CSV file: {error}"
            )
            customers = None

        if customers is not None:

            # --------------------------------------------------
            # 2. Check whether the dataset contains records
            # --------------------------------------------------

            if customers.empty:

                st.error(
                    "The uploaded dataset contains no customer records."
                )

            else:

                st.success("Customer dataset uploaded successfully!")

                st.write(
                    f"Total customer records: {len(customers):,}"
                )

                st.subheader("Dataset Preview")

                st.dataframe(
                    customers.head(),
                    use_container_width=True
                )

                # --------------------------------------------------
                # 3. Define required model features
                # --------------------------------------------------

                required_features = [
                    "Call Failure",
                    "Subscription Length",
                    "Seconds of Use",
                    "Frequency of SMS",
                    "Distinct Called Numbers",
                    "Age",
                    "Complains",
                    "Charge Amount",
                    "Tariff Plan"
                ]

                # --------------------------------------------------
                # 4. Check for missing required columns
                # --------------------------------------------------

                missing_columns = [
                    column for column in required_features
                    if column not in customers.columns
                ]

                if missing_columns:

                    st.error(
                        "Your dataset is missing some required columns."
                    )

                    missing_columns_df = pd.DataFrame({
                        "Missing Required Column": missing_columns
                    })

                    st.dataframe(
                        missing_columns_df,
                        hide_index=True,
                        use_container_width=True
                    )

                else:

                    st.success(
                        "All required model features are present!"
                    )

                    validation_passed = True

                    # --------------------------------------------------
                    # 5. Check for missing values
                    # --------------------------------------------------

                    missing_values = customers[
                        required_features
                    ].isnull().sum()

                    missing_values = missing_values[
                        missing_values > 0
                    ]

                    if not missing_values.empty:

                        validation_passed = False

                        st.error(
                            "Missing values were detected in "
                            "required model features."
                        )

                        missing_values_df = pd.DataFrame({
                            "Feature": missing_values.index,
                            "Missing Records": missing_values.values
                        })

                        st.dataframe(
                            missing_values_df,
                            hide_index=True,
                            use_container_width=True
                        )

                    else:

                        st.success(
                            "No missing values detected."
                        )

                    # --------------------------------------------------
                    # 6. Check for non-numeric values
                    # --------------------------------------------------

                    numeric_data = customers[
                        required_features
                    ].apply(
                        pd.to_numeric,
                        errors="coerce"
                    )

                    invalid_numeric_mask = (
                        customers[required_features].notna()
                        & numeric_data.isna()
                    )

                    invalid_numeric_counts = (
                        invalid_numeric_mask.sum()
                    )

                    invalid_numeric_counts = (
                        invalid_numeric_counts[
                            invalid_numeric_counts > 0
                        ]
                    )

                    if not invalid_numeric_counts.empty:

                        validation_passed = False

                        st.error(
                            "Non-numeric values were detected "
                            "in required model features."
                        )

                        invalid_numeric_df = pd.DataFrame({
                            "Feature": invalid_numeric_counts.index,
                            "Non-Numeric Records": (
                                invalid_numeric_counts.values
                            )
                        })

                        st.dataframe(
                            invalid_numeric_df,
                            hide_index=True,
                            use_container_width=True
                        )

                    else:

                        st.success(
                            "All required model features contain "
                            "numeric values."
                        )

                    # --------------------------------------------------
                    # 7. Validate categorical feature values
                    # --------------------------------------------------

                    if not missing_values.empty or not invalid_numeric_counts.empty:
                        pass

                    else:

                        customers[required_features] = numeric_data

                        valid_categories = {
                            "Complains": [0, 1],
                            "Tariff Plan": [0, 1],
                            "Charge Amount": list(range(0, 11))
                        }

                        invalid_category_details = []

                        for column, valid_values in valid_categories.items():

                            invalid_values = customers[
                                ~customers[column].isin(valid_values)
                            ][column]

                            if not invalid_values.empty:

                                validation_passed = False

                                invalid_category_details.append({
                                    "Feature": column,
                                    "Invalid Values": ", ".join(
                                        map(
                                            str,
                                            invalid_values.unique()
                                        )
                                    ),
                                    "Accepted Values": ", ".join(
                                        map(str, valid_values)
                                    ),
                                    "Affected Records": len(
                                        invalid_values
                                    )
                                })

                        if invalid_category_details:

                            st.error(
                                "Invalid categorical values were found "
                                "in your uploaded dataset."
                            )

                            invalid_category_df = pd.DataFrame(
                                invalid_category_details
                            )

                            st.dataframe(
                                invalid_category_df,
                                hide_index=True,
                                use_container_width=True
                            )

                        else:

                            st.success(
                                "All categorical feature values are valid."
                            )

                    # --------------------------------------------------
                    # 8. Check for duplicate customer IDs
                    # --------------------------------------------------

                    if "Customer ID" in customers.columns:

                        duplicate_ids = customers[
                            customers["Customer ID"].duplicated(
                                keep=False
                            )
                        ]

                        if not duplicate_ids.empty:

                            st.warning(
                                f"{len(duplicate_ids):,} records have "
                                "duplicate Customer IDs. Review them "
                                "before interpreting the results."
                            )

                        else:

                            st.success(
                                "No duplicate Customer IDs detected."
                            )

                    # --------------------------------------------------
                    # 9. Check values outside training ranges
                    # --------------------------------------------------

                    if validation_passed:

                        out_of_range_counts = {}

                        for column, (minimum, maximum) in (
                            training_ranges.items()
                        ):

                            outside_range = (
                                (customers[column] < minimum)
                                | (customers[column] > maximum)
                            )

                            count = outside_range.sum()

                            if count > 0:

                                out_of_range_counts[column] = int(count)

                        if out_of_range_counts:

                            st.warning(
                                "Some customer records contain values "
                                "outside the ranges observed during "
                                "model training. Predictions will still "
                                "be generated, but reliability may be lower."
                            )

                            range_summary = pd.DataFrame([
                                {
                                    "Feature": column,
                                    "Records Outside Range": int(count),
                                    "Training Minimum": (
                                        training_ranges[column][0]
                                    ),
                                    "Training Maximum": (
                                        training_ranges[column][1]
                                    )
                                }
                                for column, count in (
                                    out_of_range_counts.items()
                                )
                            ])

                            st.subheader("Out-of-Range Values")

                            st.dataframe(
                                range_summary,
                                hide_index=True,
                                use_container_width=True
                            )

                        else:

                            st.success(
                                "All numerical values are within "
                                "the observed training ranges."
                            )

                    # --------------------------------------------------
                    # 10. Generate batch predictions
                    # --------------------------------------------------

                    if validation_passed:

                        st.success(
                            "Dataset validation completed successfully."
                        )

                        if st.button("Generate Churn Predictions"):

                            try:

                                classes = list(model.classes_)

                                if 1 not in classes:

                                    st.error(
                                        "The trained model does not contain "
                                        "the expected churn class."
                                    )

                                else:

                                    churn_class_index = classes.index(1)

                                    churn_probabilities = (
                                        model.predict_proba(
                                            customers[required_features]
                                        )[:, churn_class_index]
                                    )

                                    churn_predictions = (
                                        churn_probabilities
                                        >= PREDICTION_THRESHOLD
                                    ).astype(int)

                                    # --------------------------------------------------
                                    # 11. Create prediction results
                                    # --------------------------------------------------

                                    results = customers.copy()

                                    results[
                                        "Churn Probability (%)"
                                    ] = (
                                        churn_probabilities * 100
                                    ).round(2)

                                    results["Predicted Churn"] = (
                                        churn_predictions
                                    )

                                    results["Prediction Result"] = (
                                        results["Predicted Churn"].map({
                                            0: "Not Likely to Churn",
                                            1: "Likely to Churn"
                                        })
                                    )

                                    # --------------------------------------------------
                                    # 12. Display prediction summary
                                    # --------------------------------------------------

                                    total_customers = len(results)

                                    predicted_churners = int(
                                        churn_predictions.sum()
                                    )

                                    predicted_non_churners = (
                                        total_customers
                                        - predicted_churners
                                    )

                                    churn_rate = (
                                        predicted_churners
                                        / total_customers
                                    ) * 100

                                    st.subheader("Prediction Summary")

                                    col1, col2, col3 = st.columns(3)

                                    col1.metric(
                                        "Total Customers",
                                        f"{total_customers:,}"
                                    )

                                    col2.metric(
                                        "Likely to Churn",
                                        f"{predicted_churners:,}"
                                    )

                                    col3.metric(
                                        "Predicted Churn Rate",
                                        f"{churn_rate:.2f}%"
                                    )

                                    st.write(
                                        f"**Not Likely to Churn:** "
                                        f"{predicted_non_churners:,}"
                                    )

                                    # --------------------------------------------------
                                    # 13. Display individual predictions
                                    # --------------------------------------------------

                                    st.subheader(
                                        "Customer Prediction Results"
                                    )

                                    st.dataframe(
                                        results,
                                        hide_index=True,
                                        use_container_width=True
                                    )

                                    # --------------------------------------------------
                                    # 14. Download prediction results
                                    # --------------------------------------------------

                                    csv_data = results.to_csv(
                                        index=False
                                    ).encode("utf-8")

                                    st.download_button(
                                        label=(
                                            "Download Prediction Results"
                                        ),
                                        data=csv_data,
                                        file_name=(
                                            "telecom_churn_predictions.csv"
                                        ),
                                        mime="text/csv"
                                    )

                            except Exception as error:

                                st.error(
                                    "Unable to generate predictions: "
                                    f"{error}"
                                )

                    else:

                        st.error(
                            "Prediction blocked. Please correct the "
                            "validation issues above and upload "
                            "the corrected dataset."
                        )

# --------------------------------------------------
# Application footer
# --------------------------------------------------

st.divider()

st.markdown(
    """
<div style="text-align: center; color: #888888;
            font-size: 13px; padding: 10px 0;">
    Created by <strong>Chukwuemeka Emmanuel</strong>
    <br>
    Data Science | Predictive Analytics | Machine Learning
</div>
    """,
    unsafe_allow_html=True
)