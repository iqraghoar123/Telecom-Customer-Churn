import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "Telco-Customer-Churn.csv"
FIGURES_DIR = PROJECT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)
df = pd.read_csv(DATA_PATH)
#DATA PREPROCESSING 
print(df.head())
print(df.tail())
print(df.dtypes)
print(df.describe(include='all'))
print("Dataset shape:", df.shape)
print("\ncolumns names:", df.columns)
print("\nMissing values in each column:\n", df.isnull().sum())
print("total duplicates:", df.duplicated().sum())
# Check columns with only one unique value
for col in df.columns:
    if df[col].nunique() <= 1:
        print(col, df[col].unique())
print(df['Churn'].isnull().sum())
print(df['Churn'].head())
print(df['Churn'].value_counts(dropna=False))
print(df['Churn'].dtype)
print(df['Churn'].isnull().sum())
print("Blank TotalCharges:",
      (df['TotalCharges'].str.strip() == '').sum())

df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'], errors='coerce'
)
print("Missing TotalCharges:",
      df['TotalCharges'].isnull().sum())
print(df[df['TotalCharges'].isnull()])
df['TotalCharges'] = df['TotalCharges'].fillna(0)
print(df.isnull().sum().sum())
print(df.dtypes)
df = df.drop('customerID', axis=1)
print(df.shape)
categorical_cols = df.select_dtypes(
    include=['object', 'category', 'string']
).columns
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
print("Categorical columns:")
print(categorical_cols)
print("\nNumerical columns:")
print(numerical_cols)
for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].unique())
df['Churn'] = df['Churn'].map({
    'No': 0,
    'Yes': 1
})
print(df['Churn'].value_counts())
binary_cols = [
    'gender',
    'Partner',
    'Dependents',
    'PhoneService',
    'PaperlessBilling'
]
for col in binary_cols:
    df[col] = df[col].map({
        'No': 0,
        'Yes': 1,
        'Female': 0,
        'Male': 1
    })
print(df[binary_cols].head())
onehot_cols = [
    'MultipleLines',
    'InternetService',
    'OnlineSecurity',
    'OnlineBackup',
    'DeviceProtection',
    'TechSupport',
    'StreamingTV',
    'StreamingMovies',
    'Contract',
    'PaymentMethod'
]
df = pd.get_dummies(
    df,
    columns=onehot_cols,
    drop_first=True,
    dtype=int
)
print(df.head())
print("New dataset shape:", df.shape)
print("Dataset shape:", df.shape)
print("\nRemaining categorical columns:")
print(df.select_dtypes(include='str').columns)
# Exploratory Data Analysis (EDA)
sns.countplot(data=df, x='Churn')
plt.title('Customer Churn Distribution')
plt.xlabel('Churn (0 = No, 1 = Yes)')
plt.ylabel('Number of Customers')
plt.savefig(FIGURES_DIR / "churn_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
numerical_cols = [
    'SeniorCitizen',
    'tenure',
    'MonthlyCharges',
    'TotalCharges'
]
df[numerical_cols].hist(
    figsize=(12, 8),
    bins=20
)
plt.suptitle('Distribution of Numerical Features')
plt.tight_layout()
plt.savefig(FIGURES_DIR / "numerical_distributions.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x='Churn', y='tenure')
plt.title('Tenure vs Customer Churn')
plt.xlabel('Churn (0 = No, 1 = Yes)')
plt.ylabel('Tenure (Months)')
plt.savefig(FIGURES_DIR / "tenure_vs_churn.png", dpi=300, bbox_inches="tight")
plt.show()
plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x='Churn', y='MonthlyCharges')
plt.title('Monthly Charges vs Customer Churn')
plt.xlabel('Churn (0 = No, 1 = Yes)')
plt.ylabel('Monthly Charges')
plt.savefig(FIGURES_DIR / "monthly_charges_vs_churn.png", dpi=300, bbox_inches="tight")
plt.show()
plt.figure(figsize=(15, 10))
sns.heatmap(df.corr(), annot=False, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()
X = df.drop('Churn', axis=1)
y = df['Churn']
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
# Standardization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# Feature extraction using PCA
pca = PCA(n_components=0.95)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)
# Results
print("Original features:", X_train.shape[1])
print("Extracted features:", X_train_pca.shape[1])
print("Explained variance ratio:")
print(pca.explained_variance_ratio_)
print("Total explained variance:")
print(sum(pca.explained_variance_ratio_))

# FEATURE SELECTION USING CORRELATION
# Step 1: Calculate correlation
correlation = X_train.join(y_train).corr(numeric_only=True)
# Step 2: Correlation with Churn
target_correlation = correlation['Churn'].drop('Churn')
print("Correlation with Churn:")
print(target_correlation.sort_values(
    key=abs, ascending=False
))
# Step 3: Visualize correlation
plt.figure(figsize=(10, 8))
target_correlation.sort_values().plot(kind='barh')
plt.title('Feature Correlation with Churn')
plt.xlabel('Correlation')
plt.ylabel('Features')
plt.tight_layout()
plt.savefig(FIGURES_DIR / "feature_correlation.png", dpi=300, bbox_inches="tight")
plt.show()
# Step 4: Select important features
threshold = 0.05
selected_features = target_correlation[
    target_correlation.abs() >= threshold
].index.tolist()
print("Selected features:")
print(selected_features)
# Step 5: Compare features
print("Original features:", X_train.shape[1])
print("Selected features:", len(selected_features))
# Step 6: Create new datasets
X_train_selected = X_train[selected_features]
X_test_selected = X_test[selected_features]
print("X_train_selected:", X_train_selected.shape)
print("X_test_selected:", X_test_selected.shape)
# FEATURE SELECTION USING MUTUAL INFORMATION
from sklearn.feature_selection import mutual_info_classif
# Step 1: Calculate Mutual Information scores
mi_scores = mutual_info_classif(
    X_train,
    y_train,
    random_state=42
)
# Step 2: Store scores in a Series
mi_scores = pd.Series(
    mi_scores,
    index=X_train.columns
)
# Step 3: Display scores
print("Mutual Information Scores:")
print(mi_scores.sort_values(ascending=False))
# Step 4: Visualize scores
plt.figure(figsize=(12, 8))
mi_scores.sort_values().plot(kind='barh')
plt.title('Mutual Information Feature Scores')
plt.xlabel('Mutual Information Score')
plt.ylabel('Features')
plt.tight_layout()
plt.savefig(FIGURES_DIR / "mutual_information.png", dpi=300, bbox_inches="tight")
plt.show()
# FEATURE SELECTION USING RFE
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
# Step 1: Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
# Step 2: Apply RFE
rfe = RFE(
    estimator=model,
    n_features_to_select=15
)
rfe.fit(X_train, y_train)
# Step 3: Get selected features
selected_features_rfe = X_train.columns[rfe.support_]
print("Selected Features:")
print(selected_features_rfe.tolist())
# Step 4: Compare features
print("Original features:", X_train.shape[1])
print("Selected features:", len(selected_features_rfe))
# Step 5: Create new datasets
X_train_rfe = X_train[selected_features_rfe]
X_test_rfe = X_test[selected_features_rfe]
print("X_train_rfe:", X_train_rfe.shape)
print("X_test_rfe:", X_test_rfe.shape)
# Step 6: Display feature ranking
rfe_ranking = pd.Series(
    rfe.ranking_,
    index=X_train.columns
)
print("Feature Rankings:")
print(rfe_ranking.sort_values())
# SELECT FEATURES USING MUTUAL INFORMATION
# Select top 15 features
selected_features_mi = mi_scores.nlargest(15).index.tolist()
print("Selected Features using Mutual Information:")
print(selected_features_mi)
print("Original features:", X_train.shape[1])
print("Selected features:", len(selected_features_mi))
# Create new datasets
X_train_mi = X_train[selected_features_mi]
X_test_mi = X_test[selected_features_mi]
print("X_train_mi:", X_train_mi.shape)
print("X_test_mi:", X_test_mi.shape)
# MODEL TRAINING AND COMPARISON
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
datasets = {
    'Original': (X_train, X_test),
    'PCA': (X_train_pca, X_test_pca),
    'Correlation': (X_train_selected, X_test_selected),
    'Mutual Information': (X_train_mi, X_test_mi),
    'RFE': (X_train_rfe, X_test_rfe)
}
results = []
trained_models = {}
predictions = {}
probabilities = {}
for dataset_name, (Xtr, Xte) in datasets.items():
    models = {
        'Logistic Regression': make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                class_weight='balanced',
                random_state=42
            )
        ),

        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight='balanced'
        )
    }

    for model_name, model in models.items():

        # Train model
        model.fit(Xtr, y_train)

        # Predictions
        y_pred = model.predict(Xte)
        y_prob = model.predict_proba(Xte)[:, 1]

        # Save trained model
        key = (dataset_name, model_name)

        trained_models[key] = model
        predictions[key] = y_pred
        probabilities[key] = y_prob

        # Evaluation
        results.append({
            'Dataset': dataset_name,
            'Model': model_name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(
                y_test, y_pred, zero_division=0
            ),
            'Recall': recall_score(
                y_test, y_pred, zero_division=0
            ),
            'F1 Score': f1_score(
                y_test, y_pred, zero_division=0
            ),
            'ROC-AUC': roc_auc_score(y_test, y_prob)
        })

# Comparison table
results_df = pd.DataFrame(results)
print("FINAL MODEL COMPARISON:")
print(results_df.round(4).to_string(index=False))
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

for key, y_pred in predictions.items():

    dataset_name, model_name = key

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['No Churn', 'Churn'],
        yticklabels=['No Churn', 'Churn']
    )

    plt.title(
        f'Confusion Matrix: {model_name} - {dataset_name}'
    )

    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    filename = f"confusion_matrix_{dataset_name}_{model_name}.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.show()

    from sklearn.metrics import roc_curve, auc

plt.figure(figsize=(10, 8))

for key, y_prob in probabilities.items():

    dataset_name, model_name = key

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_prob
    )

    roc_auc = auc(fpr, tpr)
    plt.plot(
        fpr,
        tpr,
        label=f'{model_name} - {dataset_name} (AUC={roc_auc:.3f})'
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle='--',
    label='Random Classifier'
)

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc='upper left'
)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "roc_curve_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
from sklearn.metrics import precision_recall_curve, average_precision_score
plt.figure(figsize=(10, 8))
for key, y_prob in probabilities.items():

    dataset_name, model_name = key

    precision, recall, thresholds = precision_recall_curve(
        y_test,
        y_prob
    )

    ap = average_precision_score(
        y_test,
        y_prob
    )

    plt.plot(
        recall,
        precision,
        label=f'{model_name} - {dataset_name} (AP={ap:.3f})'
    )
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve Comparison')
plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc='upper left'
)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "precision_recall_curve.png", dpi=300, bbox_inches="tight")
plt.show()
# BEST MODEL SELECTION
best_model_row = results_df.loc[
    results_df['F1 Score'].idxmax()
]
best_dataset = best_model_row['Dataset']
best_model_name = best_model_row['Model']

best_key = (best_dataset, best_model_name)

final_model = trained_models[best_key]

print("BEST MODEL:", best_model_name)
print("FEATURE SET:", best_dataset)

print("\nBest Model Performance:")
print(best_model_row)