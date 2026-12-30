# Input Schema: Iranian Telecom Churn Prediction Model

## 1. Purpose

This document defines the input requirements for the trained Iranian Telecom Customer Churn Prediction model. It specifies the nine predictor features, expected data types, observed training-data ranges, categorical encodings and validation rules for deployment.

## 2. Model Input Features

The model requires nine predictor features:

| Feature | Data Type | Observed Min | Observed Max | Unique Values |
|---|---|---:|---:|---:|
| Call Failure | Integer | 0 | 36 | 37 |
| Subscription Length | Integer | 3 | 47 | 45 |
| Seconds of Use | Integer | 0 | 17,090 | 1,506 |
| Frequency of SMS | Integer | 0 | 522 | 379 |
| Distinct Called Numbers | Integer | 0 | 97 | 90 |
| Age | Integer | 15 | 55 | 5 |
| Complains | Integer | 0 | 1 | 2 |
| Charge Amount | Integer | 0 | 10 | 11 |
| Tariff Plan | Integer | 0 | 1 | 2 |

*Observed minimum and maximum values represent the training data, not necessarily universal business limits.*

## 3. Categorical Encoding

The following model-ready encodings must be preserved:

**Complains**

| Value | Meaning |
|---:|---|
| 0 | No complaint |
| 1 | Complaint recorded |

**Tariff Plan**

| Model Value | Original Value | Meaning |
|---:|---:|---|
| 0 | 1 | Pay-as-you-go |
| 1 | 2 | Contractual |

**Charge Amount**

Accept only the observed integer categories from 0 to 10. Note that the value 10 was retained in the dataset despite the original dataset documentation describing a 0–9 range.

## 4. Input Validation

The application will implement two levels of validation.

### Hard Validation: Reject Invalid Inputs

- All nine required features must be provided.
- Inputs must use compatible numerical data types.
- Count-based features must be non-negative integers.
- Age must be a plausible human age.
- `Complains` must be 0 or 1.
- `Charge Amount` must be an integer from 0 to 10.
- `Tariff Plan` must be 0 or 1 after encoding.

### Soft Validation: Accept with Warning

For numerical and count-based features, valid inputs outside the observed training-data ranges will be accepted with a warning.

Values within the observed ranges but absent from the training data's unique values may also be accepted.

These warnings indicate that the model's reliability for such inputs has not been independently established. They do not automatically mean the prediction is incorrect.

## 5. Model Compatibility

The saved Scikit-learn pipeline contains:

- `ColumnTransformer` for preprocessing.
- `StandardScaler` applied to numerical features.
- Passthrough transformation for categorical features.
- Logistic Regression classifier.

Input data must preserve the expected feature names, compatible data types and model-ready categorical encodings.

The application must use the saved pipeline rather than independently recreating its preprocessing steps.

## 6. Prediction Threshold

The selected classification threshold is **0.25**.

| Predicted Churn Probability | Classification |
|---|---|
| Below 0.25 | Not flagged as likely to churn |
| 0.25 or above | Flagged as likely to churn |

These classifications represent model-based risk indications and should support, not replace, customer retention decisions.

## 7. Deployment Considerations

- The application must supply all nine required predictors.
- Tariff Plan selections should be presented using understandable descriptions and converted to the correct model encoding.
- Inputs outside observed training ranges should trigger appropriate warnings.
- Predictions should be interpreted cautiously, particularly for inputs not represented in the training data.
- The model's predictions should be treated as decision-support information, not certainty about future customer behaviour.