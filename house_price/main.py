import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input


# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv("dataset.csv")

print("=" * 60)
print("HOUSE PRICE PREDICTION - DEEP LEARNING")
print("=" * 60)

print("\nDataset:")
print(df.head())

print("\nShape:", df.shape)


# =========================================================
# FEATURES AND TARGET
# =========================================================

x = df.drop("price", axis=1)
y = df["price"]


# =========================================================
# TRAIN TEST SPLIT
# =========================================================

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)


print("\nTraining data:", x_train.shape)
print("Testing data:", x_test.shape)


# =========================================================
# CREATE SEPARATE SCALERS
# =========================================================

x_scaler = StandardScaler()
y_scaler = StandardScaler()


# Scale X
x_train = x_scaler.fit_transform(x_train)
x_test = x_scaler.transform(x_test)


# Scale y
y_train = y_scaler.fit_transform(
    y_train.values.reshape(-1, 1)
)

y_test = y_scaler.transform(
    y_test.values.reshape(-1, 1)
)


# =========================================================
# DEEP LEARNING MODEL
# =========================================================

model = Sequential([
    Input(shape=(7,)),

    Dense(64, activation="relu"),
    Dense(32, activation="relu"),
    Dense(16, activation="relu"),
    Dense(8, activation="relu"),

    Dense(1)
])


# =========================================================
# COMPILE MODEL
# =========================================================

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)


# =========================================================
# TRAIN MODEL
# =========================================================

history = model.fit(
    x_train,
    y_train,
    epochs=200,
    batch_size=8,
    validation_split=0.2,
    verbose=1
)


# =========================================================
# TEST MODEL
# =========================================================

loss, mae = model.evaluate(
    x_test,
    y_test,
    verbose=0
)

print("\nScaled Test Loss:", loss)
print("Scaled Test MAE:", mae)


# =========================================================
# PREDICTION
# =========================================================

predictions_scaled = model.predict(
    x_test,
    verbose=0
)


# Convert predictions back to original price
predictions = y_scaler.inverse_transform(
    predictions_scaled
).flatten()


# Convert actual values back to original price
actual_prices = y_scaler.inverse_transform(
    y_test
).flatten()


# =========================================================
# SHOW FIRST PREDICTION
# =========================================================

print("\nFirst Prediction:", round(predictions[0], 2))
print("Actual Price:", round(actual_prices[0], 2))


# =========================================================
# EVALUATION METRICS
# =========================================================

mse = mean_squared_error(
    actual_prices,
    predictions
)

mae = mean_absolute_error(
    actual_prices,
    predictions
)

rmse = root_mean_squared_error(
    actual_prices,
    predictions
)

r2 = r2_score(
    actual_prices,
    predictions
)


print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print("MSE :", round(mse, 2))
print("MAE :", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2  :", round(r2, 2))


# =========================================================
# SAVE MODEL AND SCALERS
# =========================================================

model.save("house_model.keras")

joblib.dump(
    x_scaler,
    "house_x_scaler.pkl"
)

joblib.dump(
    y_scaler,
    "house_y_scaler.pkl"
)


print("\nModel saved as: house_model.keras")
print("X scaler saved as: house_x_scaler.pkl")
print("Y scaler saved as: house_y_scaler.pkl")