

# Install core data science libraries
!pip install numpy pandas matplotlib seaborn scikit-learn

# Install gradient boosting models (best for Kaggle tabular data)
!pip install xgboost lightgbm catboost

# Optional: for progress bars and notebook utilities
!pip install tqdm ipykernel

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Machine learning utilities
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, mean_squared_error

# Gradient Boosting Model (main model)
from xgboost import XGBClassifier, XGBRegressor

# Ignore warnings for clean output
import warnings
warnings.filterwarnings("ignore")

# Load training and test datasets
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# Display dataset dimensions
print("Train dataset shape:", train_df.shape)
print("Test dataset shape:", test_df.shape)


# Display first 5 rows of training data
train_df.head()


# Check data types and missing values
train_df.info()


# Statistical summary for numerical columns
train_df.describe()


# Check missing values in each column
missing_values = train_df.isnull().sum().sort_values(ascending=False)
missing_values


plt.figure(figsize=(10,5))
sns.heatmap(train_df.isnull(), cbar=False)
plt.title("Missing Values Heatmap")
plt.show()


# Show column names
train_df.columns


TARGET = "exam_score"


plt.figure(figsize=(8,5))
sns.histplot(train_df[TARGET], kde=True, bins=30)
plt.title("Distribution of Exam Score (Target Variable)")
plt.xlabel("Exam Score")
plt.ylabel("Frequency")
plt.show()


TARGET = "exam_score"


plt.figure(figsize=(8,5))
sns.histplot(train_df[TARGET], kde=True, bins=30)
plt.title("Distribution of Exam Score (Target Variable)")
plt.xlabel("Exam Score")
plt.ylabel("Frequency")
plt.show()


# Define target variable
TARGET = "exam_score"

# Drop ID column (not useful for learning)
train_df = train_df.drop(columns=["id"])
test_df = test_df.drop(columns=["id"])


# Separate features (X) and target (y)
X = train_df.drop(columns=[TARGET])
y = train_df[TARGET]

print("Feature matrix shape:", X.shape)
print("Target vector shape:", y.shape)


# Identify categorical columns
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numerical_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

print("Categorical columns:", categorical_cols)
print("Numerical columns:", numerical_cols)


# Label encode categorical columns
from sklearn.preprocessing import LabelEncoder

label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    test_df[col] = le.transform(test_df[col])
    label_encoders[col] = le


from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42
)

print("Training set:", X_train.shape)
print("Validation set:", X_val.shape)


from xgboost import XGBRegressor

# Initialize the model
xgb_model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)


# Train the model
xgb_model.fit(X_train, y_train)

print("Model training completed successfully!")


from sklearn.metrics import mean_squared_error
import numpy as np

# Predict on validation data
y_val_pred = xgb_model.predict(X_val)

# Calculate RMSE
rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
print("Validation RMSE:", rmse)


rmse_percentage = (rmse / 100) * 100
print(f"Validation RMSE Percentage: {rmse_percentage:.2f}%")


from sklearn.metrics import r2_score

r2 = r2_score(y_val, y_val_pred)
print(f"R² Score: {r2:.4f}")


accuracy_percentage = 100 - rmse
print(f"Approximate Model Accuracy: {accuracy_percentage:.2f}%")


from sklearn.metrics import r2_score

r2 = r2_score(y_val, y_val_pred)

print(f"R² Score: {r2:.4f}")
print(f"Model Accuracy (R²): {r2 * 100:.2f}%")


# Reload original data to avoid label-encoding contamination
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

TARGET = "exam_score"

# Drop ID
train_df = train_df.drop(columns=["id"])
test_df = test_df.drop(columns=["id"])

X = train_df.drop(columns=[TARGET])
y = train_df[TARGET]


# One-hot encode categorical variables
X_encoded = pd.get_dummies(X, drop_first=True)
test_encoded = pd.get_dummies(test_df, drop_first=True)

# Align train and test columns
X_encoded, test_encoded = X_encoded.align(test_encoded, join="left", axis=1, fill_value=0)

print(X_encoded.shape, test_encoded.shape)


from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val = train_test_split(
    X_encoded, y,
    test_size=0.2,
    random_state=42
)


for df in [X_train, X_val]:
    df["study_efficiency"] = df["study_hours"] * df["class_attendance"]
    df["sleep_balance"] = df["sleep_hours"] * df.filter(like="sleep_quality").sum(axis=1)


from xgboost import XGBRegressor

xgb_strong = XGBRegressor(
    n_estimators=1200,
    learning_rate=0.03,
    max_depth=8,
    min_child_weight=5,
    subsample=0.85,
    colsample_bytree=0.85,
    gamma=0.1,
    reg_alpha=0.5,
    reg_lambda=1.0,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)


xgb_strong.fit(X_train, y_train)



from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

y_pred = xgb_strong.predict(X_val)

rmse_new = np.sqrt(mean_squared_error(y_val, y_pred))
r2_new = r2_score(y_val, y_pred)

print(f"RMSE: {rmse_new:.3f}")
print(f"R²: {r2_new * 100:.2f}%")


# Copy to avoid SettingWithCopyWarning
X_train_fe = X_train.copy()
X_val_fe = X_val.copy()

# Core interaction features
X_train_fe["study_efficiency"] = X_train_fe["study_hours"] * X_train_fe["class_attendance"]
X_val_fe["study_efficiency"] = X_val_fe["study_hours"] * X_val_fe["class_attendance"]

X_train_fe["sleep_study_balance"] = X_train_fe["sleep_hours"] * X_train_fe["study_hours"]
X_val_fe["sleep_study_balance"] = X_val_fe["sleep_hours"] * X_val_fe["study_hours"]

X_train_fe["attendance_sleep_ratio"] = X_train_fe["class_attendance"] / (X_train_fe["sleep_hours"] + 1)
X_val_fe["attendance_sleep_ratio"] = X_val_fe["class_attendance"] / (X_val_fe["sleep_hours"] + 1)


xgb_strong.fit(X_train_fe, y_train)


y_pred_fe = xgb_strong.predict(X_val_fe)

rmse_fe = np.sqrt(mean_squared_error(y_val, y_pred_fe))
r2_fe = r2_score(y_val, y_pred_fe)

print(f"Feature-Engineered RMSE: {rmse_fe:.3f}")
print(f"Feature-Engineered R²: {r2_fe * 100:.2f}%")


# Train final model on full dataset
xgb_strong.fit(X_encoded, y)

print("Final model trained on full dataset")


test_predictions = xgb_strong.predict(test_encoded)

test_predictions[:10]


submission = pd.read_csv("sample_submission.csv")

submission["exam_score"] = test_predictions

submission.to_csv("submission.csv", index=False)

submission.head()


import joblib

# Save trained model
joblib.dump(xgb_strong, "exam_score_model.pkl")

# Save feature columns (needed for web app)
joblib.dump(X_encoded.columns.tolist(), "model_features.pkl")

print("Model and feature list saved successfully!")


# Identify numerical columns
numerical_cols = train_df.select_dtypes(include=["int64", "float64"]).columns.tolist()

print("Numerical Features:")
numerical_cols


# Summary statistics for numerical features
train_df[numerical_cols].describe()


import matplotlib.pyplot as plt

train_df[numerical_cols].hist(
    figsize=(14, 10),
    bins=30,
    edgecolor="black"
)

plt.suptitle("Distribution of Numerical Features", fontsize=16)
plt.tight_layout()
plt.show()


plt.figure(figsize=(14, 6))
train_df[numerical_cols].boxplot()
plt.title("Boxplot of Numerical Features")
plt.xticks(rotation=45)
plt.show()


import seaborn as sns

plt.figure(figsize=(10, 8))
correlation_matrix = train_df[numerical_cols].corr()

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)

plt.title("Correlation Heatmap of Numerical Features")
plt.show()


TARGET = "exam_score"

for col in numerical_cols:
    if col != TARGET:
        plt.figure(figsize=(5,4))
        sns.scatterplot(x=train_df[col], y=train_df[TARGET])
        plt.title(f"{col} vs {TARGET}")
        plt.show()


# Identify categorical (object-type) columns
categorical_cols = train_df.select_dtypes(include=["object"]).columns.tolist()

print("Categorical Features:")
categorical_cols


# Display unique values and their counts for each categorical feature
for col in categorical_cols:
    print(f"\n--- {col} ---")
    print(train_df[col].value_counts())


import matplotlib.pyplot as plt
import seaborn as sns

for col in categorical_cols:
    plt.figure(figsize=(6,4))
    sns.countplot(
        data=train_df,
        x=col,
        order=train_df[col].value_counts().index
    )
    plt.title(f"Distribution of {col}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


TARGET = "exam_score"

for col in categorical_cols:
    plt.figure(figsize=(6,4))
    sns.barplot(
        x=col,
        y=TARGET,
        data=train_df,
        estimator="mean"
    )
    plt.title(f"Average {TARGET} by {col}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


# Create pivot tables showing mean exam score by category
for col in categorical_cols:
    pivot = train_df.pivot_table(
        values=TARGET,
        index=col,
        aggfunc="mean"
    ).sort_values(by=TARGET, ascending=False)

    print(f"\nMean {TARGET} by {col}:")
    print(pivot)


for col in categorical_cols:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=col, y=TARGET, data=train_df)
    plt.title(f"{TARGET} Distribution by {col}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


# Copy data to avoid modifying originals
fe_df = train_df.copy()

# Feature engineering
fe_df["study_efficiency"] = fe_df["study_hours"] * fe_df["class_attendance"]
fe_df["sleep_study_balance"] = fe_df["sleep_hours"] * fe_df["study_hours"]
fe_df["attendance_sleep_ratio"] = fe_df["class_attendance"] / (fe_df["sleep_hours"] + 1)

fe_df.head()


TARGET = "exam_score"

# Original numerical features
original_corr = train_df.corr(numeric_only=True)[TARGET].sort_values(ascending=False)

# New correlation after feature engineering
engineered_corr = fe_df.corr(numeric_only=True)[TARGET].sort_values(ascending=False)

print("Correlation BEFORE Feature Engineering:\n")
print(original_corr)

print("\nCorrelation AFTER Feature Engineering:\n")
print(engineered_corr)


import seaborn as sns
import matplotlib.pyplot as plt

engineered_features = [
    "study_efficiency",
    "sleep_study_balance",
    "attendance_sleep_ratio"
]

for col in engineered_features:
    plt.figure(figsize=(5,4))
    sns.scatterplot(x=fe_df[col], y=fe_df[TARGET])
    plt.title(f"{col} vs {TARGET}")
    plt.tight_layout()
    plt.show()


from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor
import numpy as np

# Prepare baseline data
X_base = pd.get_dummies(train_df.drop(columns=[TARGET]), drop_first=True)
y = train_df[TARGET]

# Prepare engineered data
X_fe = pd.get_dummies(fe_df.drop(columns=[TARGET]), drop_first=True)

# Align columns
X_base, X_fe = X_base.align(X_fe, join="left", axis=1, fill_value=0)

# Train-validation split
Xb_train, Xb_val, y_train, y_val = train_test_split(X_base, y, test_size=0.2, random_state=42)
Xf_train, Xf_val, _, _ = train_test_split(X_fe, y, test_size=0.2, random_state=42)

# Train baseline model
model_base = XGBRegressor(random_state=42, n_jobs=-1)
model_base.fit(Xb_train, y_train)

# Train feature-engineered model
model_fe = XGBRegressor(random_state=42, n_jobs=-1)
model_fe.fit(Xf_train, y_train)

# Evaluate
r2_base = r2_score(y_val, model_base.predict(Xb_val))
r2_fe = r2_score(y_val, model_fe.predict(Xf_val))

print(f"Baseline R²: {r2_base * 100:.2f}%")
print(f"Feature Engineered R²: {r2_fe * 100:.2f}%")


import pandas as pd

importance_df = pd.DataFrame({
    "Feature": Xf_train.columns,
    "Importance": model_fe.feature_importances_
}).sort_values(by="Importance", ascending=False)

importance_df.head(10)


import pandas as pd

# Create a DataFrame of feature importances
feature_importance_df = pd.DataFrame({
    "Feature": X_encoded.columns,
    "Importance": xgb_strong.feature_importances_
})

# Sort by importance
feature_importance_df = feature_importance_df.sort_values(
    by="Importance",
    ascending=False
)

feature_importance_df.head(10)


import matplotlib.pyplot as plt
import seaborn as sns

top_n = 15

plt.figure(figsize=(10, 6))
sns.barplot(
    data=feature_importance_df.head(top_n),
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Most Important Features (XGBoost)")
plt.xlabel("Feature Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()


# Group feature importances by original feature name
feature_importance_df["Base_Feature"] = feature_importance_df["Feature"].apply(
    lambda x: x.split("_")[0]
)

grouped_importance = (
    feature_importance_df
    .groupby("Base_Feature")["Importance"]
    .sum()
    .sort_values(ascending=False)
)

grouped_importance.head(10)


plt.figure(figsize=(10, 6))
grouped_importance.head(10).plot(kind="barh")

plt.title("Grouped Feature Importance (Original Features)")
plt.xlabel("Total Importance")
plt.ylabel("Feature")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()


residuals = y_val - y_val_pred

plt.figure(figsize=(6,4))
sns.histplot(residuals, bins=30, kde=True)
plt.title("Residual Distribution (Validation)")
plt.xlabel("Residual (Actual - Predicted)")
plt.tight_layout()
plt.show()


plt.figure(figsize=(6,4))
sns.scatterplot(x=y_val_pred, y=residuals, alpha=0.4)
plt.axhline(0, color="red", linestyle="--")

plt.xlabel("Predicted Exam Score")
plt.ylabel("Residual")
plt.title("Residuals vs Predicted Values")
plt.tight_layout()
plt.show()


import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(6,6))
sns.scatterplot(x=y_val, y=y_val_pred, alpha=0.4)
plt.plot([y_val.min(), y_val.max()],
         [y_val.min(), y_val.max()],
         color="red", linestyle="--")

plt.xlabel("Actual Exam Score")
plt.ylabel("Predicted Exam Score")
plt.title("Actual vs Predicted Exam Scores (Validation)")
plt.tight_layout()
plt.show()


# Create score bins
bins = [0, 40, 60, 80, 100]
labels = ["Low", "Medium", "High", "Very High"]

score_bins = pd.cut(y_val, bins=bins, labels=labels)

error_by_bin = (
    abs(residuals)
    .groupby(score_bins)
    .mean()
)

error_by_bin
