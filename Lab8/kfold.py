import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

# Load dataset
raw_data = pd.read_csv("/content/titanic.csv")

# Select features
feature_columns = ["Pclass", "Gender", "Age", "SibSp", "Parch", "Fare"]
data = raw_data[["Survived"] + feature_columns].copy()

# Encode Gender
encoder = LabelEncoder()
data["Gender"] = encoder.fit_transform(data["Gender"].astype(str))

# Handle missing Age values
imputer = SimpleImputer(strategy="median")
data[["Age"]] = imputer.fit_transform(data[["Age"]])

# Separate features and target
X = data.drop("Survived", axis=1)
y = data["Survived"]

# Create 5 folds
folds = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

# Create Random Forest model
model = RandomForestClassifier(random_state=42)

# Get predictions using cross validation
predictions = cross_val_predict(
    model, X, y, cv=folds
)

# Get prediction probabilities
probabilities = cross_val_predict(
    model, X, y, cv=folds, method="predict_proba"
)[:, 1]

# Calculate confusion matrix
tn, fp, fn, tp = confusion_matrix(y, predictions).ravel()

# Calculate evaluation metrics
accuracy = accuracy_score(y, predictions)

precision = precision_score(
    y, predictions, zero_division=0
)

recall = recall_score(
    y, predictions, zero_division=0
)

f1 = f1_score(
    y, predictions, zero_division=0
)

specificity = tn / (tn + fp)

auc = roc_auc_score(y, probabilities)

# Display results
print("Confusion Matrix:")
print(confusion_matrix(y, predictions))

print("\nEvaluation Results")
print("Accuracy:", round(accuracy, 3))
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1-score:", round(f1, 3))
print("Specificity:", round(specificity, 3))
print("ROC-AUC:", round(auc, 3))