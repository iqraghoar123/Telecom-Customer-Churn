# Telecom Customer Churn Prediction

## Project Overview
This project analyzes customer churn in the telecommunications industry and applies machine learning classification algorithms to predict whether a customer will leave the service.

## Dataset
- Dataset: IBM Telco Customer Churn
- Observations: 7,043 customers
- Target variable: Churn (Yes/No)
- The dataset is stored in the `data/` folder.

## Project Structure
```text
Telecom_Customer_Churn/
├── data/
│   └── Telco-Customer-Churn.csv
├── src/
│   └── tools and thechniques (python).py
├── figures/
├── requirements.txt
└── README.md
```

## Tools and Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Methodology
1. Data loading and inspection
2. Data preprocessing
3. Exploratory Data Analysis (EDA)
4. Data visualization
5. Train-test splitting
6. Feature extraction using PCA
7. Feature selection using:
   - Correlation
   - Mutual Information
   - Recursive Feature Elimination (RFE)
8. Model training using:
   - Logistic Regression
   - Random Forest
9. Model evaluation using:
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - ROC-AUC

## Visualizations
The `figures/` folder contains the graphs generated during exploratory data analysis, feature selection, and model evaluation.

## Installation
Install the required libraries:

```bash
pip install -r requirements.txt
```

## How to Run
Run the Python script from the project root:

```bash
python "src/tools and thechniques (python).py"
```

## Authors
- Iqra Shaheen
- Laiba Asghar