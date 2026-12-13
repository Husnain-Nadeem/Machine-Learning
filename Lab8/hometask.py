import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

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

# Split 80% temporary and 20% testing
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Split temporary data into 60% training and 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

# Test different maximum depths
depth_values = [2, 4, 6, 8, None]
results = []

for depth in depth_values:
    model = RandomForestClassifier(
        max_depth=depth, random_state=42
    )

    model.fit(X_train, y_train)

    train_accuracy = accuracy_score(
        y_train, model.predict(X_train)
    )

    val_accuracy = accuracy_score(
        y_val, model.predict(X_val)
    )

    results.append([depth, train_accuracy, val_accuracy])

# Display results
result_table = pd.DataFrame(
    results,
    columns=["Max Depth", "Training Accuracy", "Validation Accuracy"]
)

print(result_table)

# Select best depth
best_depth = result_table.loc[
    result_table["Validation Accuracy"].idxmax(), "Max Depth"
]

if pd.isna(best_depth):
    best_depth = None

print("Best depth:", best_depth)

# Train final model
best_model = RandomForestClassifier(
    max_depth=best_depth, random_state=42
)

best_model.fit(X_train, y_train)

# Final evaluation
print("Training Accuracy:",
      accuracy_score(y_train, best_model.predict(X_train)))

print("Validation Accuracy:",
      accuracy_score(y_val, best_model.predict(X_val)))

print("Testing Accuracy:",
      accuracy_score(y_test, best_model.predict(X_test)))