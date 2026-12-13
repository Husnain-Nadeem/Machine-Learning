
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Dataset load kar rahe hain
X, y = load_iris(return_X_y=True)

# Data ko training aur testing mein divide kar rahe hain
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Data ko aik jaisi scale par la rahe hain
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Neural network bana rahe hain
model = keras.Sequential([
    layers.Input(shape=(4,)),
    layers.Dense(64, activation="relu"),
    layers.Dense(3, activation="softmax")
])

# Model ko compile kar rahe hain
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Model ko training data de kar train kar rahe hain
model.fit(X_train, y_train, epochs=50)

# Model ki testing kar rahe hain
loss, accuracy = model.evaluate(X_test, y_test)

print("Test Accuracy:", accuracy)

# Aik flower ki prediction check kar rahe hain
prediction = model.predict(X_test[:1])
print("Predicted Flower:", prediction.argmax())
print("Actual Flower:", y_test[0])
