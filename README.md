# Customer Churn Prediction and Retention Strategy

## Project Overview

Customer churn is a major challenge for telecommunications businesses because losing existing customers can affect revenue and long-term business growth.

This project explores customer behaviour in an Iranian telecommunications dataset to identify patterns associated with customer churn and develop a machine learning model that can help prioritise customers for retention efforts.

The project combines exploratory data analysis, data preparation, predictive modelling and business interpretation to translate customer data into actionable insights.

## Live Application

Try the deployed customer churn prediction application:

[Launch Iranian Telecom Churn Prediction App](https://iranian-telecom-churn-prediction-yp7tuwogglswx5wbelppdv.streamlit.app/)

## Business Problem

The business needs to better understand why customers leave and identify customers who may be at risk of churning.

The objective is to develop a predictive model that estimates customer churn risk and supports more informed customer-retention decisions.

## Dataset

The project uses the Iranian Churn Dataset obtained from the UCI Machine Learning Repository.

- **Total records:** 3,150 customers
- **Total variables:** 14
- **Target variable:** Churn
- **Non-churn customers:** 2,655 (84.29%)
- **Churn customers:** 495 (15.71%)

Dataset source: [UCI Machine Learning Repository – Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset)

## Project Workflow

The project followed these stages:

1. Business problem definition
2. Data understanding and quality assessment
3. Exploratory data analysis
4. Data cleaning and preparation
5. Feature selection and multicollinearity assessment
6. Logistic Regression model development
7. Model validation and evaluation
8. Prediction threshold selection
9. Business interpretation and retention recommendations

A group-aware validation approach was used to reduce the risk of similar customer profiles appearing across training and validation data.

## Key Findings

- **Customer complaints:** Customers who submitted complaints had an observed churn rate of **82.99%**, compared with **10.14%** among customers without complaints. This was the most prominent relationship identified in the analysis, highlighting complaint handling as an important area for retention investigation.

- **Tariff plans:** Customers on Plan 1 (pay-as-you-go) had an observed churn rate of **16.83%**, compared with **2.45%** for customers on Plan 2 (contractual). This suggests a substantial difference in retention patterns between the two customer groups.

- **Charge Amount:** Customers in category 0 had an observed churn rate of **23.81%**, considerably higher than the **6.97%** recorded in category 1. Churn rates generally declined across categories 1–4, while categories 5–10 recorded no observed churn. However, these higher categories contained relatively few customers, and the business meaning of this variable requires further investigation.

- **Call Failures:** Customers with 21 or more call failures had a complaint rate of **23.79%**, compared with **4.67%** among those with 0–5 failures. This suggests a relationship between frequent call failures and customer dissatisfaction.

- **Customer Usage Behaviour:** `Seconds of Use` and `Frequency of use` were strongly correlated (approximately **0.95**), indicating substantial overlap in the information they provide. `Frequency of use` was therefore excluded from the selected model to reduce multicollinearity. The selected model also showed negative associations between churn likelihood and `Seconds of Use`, `Frequency of SMS`, and `Distinct Called Numbers`.

- **Model Interpretation:** `Complains` had the strongest positive coefficient in the selected Logistic Regression model, while `Call Failure` also had a positive association with predicted churn. These relationships indicate patterns learned by the model, not proof of causation.

- **Customer Retention Opportunity:** The findings suggest that complaint resolution, service reliability and tariff-plan suitability deserve particular attention when investigating customer churn. Model predictions can help prioritise customers for follow-up, but should not be treated as confirmation that a customer will leave.

*Note: These are observed relationships within the dataset and do not establish that any individual factor directly causes customer churn.*

## Model Development and Evaluation

Logistic Regression was selected for the final modelling approach.

The final model used a probability threshold of 0.25 to identify customers for potential retention follow-up. This threshold reflected the project's assumption that missing a potential churner could be more costly than unnecessarily flagging a customer for review.

### Final Holdout Performance

| Metric | Result |
|---|---:|
| Accuracy | 86.37% |
| Precision | 53.44% |
| Recall | 73.68% |
| F1-score | 61.95% |
| ROC-AUC | 92.66% |

**Confusion Matrix**

| | Predicted Not Churn | Predicted Churn |
|---|---:|---:|
| Actual Not Churn | 475 | 61 |
| Actual Churn | 25 | 70 |

The model identified 70 of the 95 actual churners in the holdout dataset. It also flagged 61 customers who did not churn.

This demonstrates the trade-off between identifying potential churners and generating unnecessary retention follow-up cases.

## Business Recommendations

Based on the findings, the following actions are recommended:

- Improve complaint handling and ensure customer issues receive timely follow-up.
- Investigate service reliability, particularly among customers experiencing frequent call failures.
- Review tariff plans and assess whether customers are on plans that suit their usage patterns.
- Use model predictions to prioritise customers for retention follow-up rather than treating predictions as confirmed churn.
- Track retention campaign outcomes to determine whether interventions actually reduce churn.

## Limitations

- The dataset represents one telecommunications provider and may not reflect customer behaviour across other markets.
- Some variable definitions and their operational meanings are not fully clear.
- The model's predictions require further testing on newer and independent customer data.
- The effectiveness of the recommended retention interventions has not been established through this project.

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- GitHub

## Project Files

- **Jupyter Notebook:** Contains the complete analysis, data preparation, model development and evaluation.
- **Business Analysis Report:** Presents the business problem, findings, model performance, recommendations and limitations.

## Conclusion

This project demonstrates how customer data can be analysed and used to develop a predictive model for identifying potential customer churn.

Beyond model development, the analysis translates the findings into practical recommendations that could help a telecommunications business prioritise customer-retention efforts.

Further development could include deploying the model as an interactive prediction application, monitoring its performance and measuring the effectiveness of retention interventions.
