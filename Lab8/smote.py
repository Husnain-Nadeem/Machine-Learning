import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE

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

# Create imbalanced dataset
died = data[data["Survived"] == 0]

survivors = data[data["Survived"] == 1].sample(
    47, random_state=42
)

imbalanced_data = pd.concat(
    [died, survivors]
).sample(frac=1, random_state=42)

# Separate features and target
X_imb = imbalanced_data.drop("Survived", axis=1)
y_imb = imbalanced_data["Survived"]

# Display original class counts
print("Original Class Counts:")
print(y_imb.value_counts())

# Create 5 folds
folds = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

# Select one training fold
train_index, test_index = next(
    folds.split(X_imb, y_imb)
)

X_train = X_imb.iloc[train_index]
y_train = y_imb.iloc[train_index]

# Apply SMOTE
smote = SMOTE(random_state=42)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train, y_train
)

# Display results after SMOTE
print("\nAfter SMOTE:")
print(pd.Series(y_train_balanced).value_counts())