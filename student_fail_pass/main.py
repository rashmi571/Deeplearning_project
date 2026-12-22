import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Input
)

print("=" * 60)
print("STUDENT PASS / FAIL DEEP LEARNING PROJECT")
print("=" * 60)

print()

print("TensorFlow Version:", tf.__version__)

print()
# ============================================================
# STEP 2: Load Dataset
# ============================================================

print("=" * 60)
print("STEP 1: LOADING DATASET")
print("=" * 60)

df = pd.read_csv("dataset.csv")

print()

print("Dataset loaded successfully!")

print()

print("First 5 records:")
print(df.head())

print()

print("Dataset Shape:")
print(df.shape)

print()

# ============================================================
# STEP 3: Check Dataset
# ============================================================

print("=" * 60)
print("STEP 2: DATASET INFORMATION")
print("=" * 60)

print()

print("Columns:")
print(df.columns.tolist())

print()

# ============================================================
# STEP 5: Train-Test Split
# ============================================================

print("=" * 60)
print("STEP 4: TRAIN TEST SPLIT")
print("=" * 60)

print()


# ============================================================
# STEP 4: Separate X and y
# ============================================================

print("=" * 60)
print("STEP 3: SEPARATING FEATURES AND TARGET")
print("=" * 60)

print()

# Input Features
X = df[
    [
        "Study_Hours",
        "Attendance",
        "Previous_Marks"
    ]
]

# Target
y = df["Result"]


print("Input Features:")
print(X.head())

print()

print("Target:")
print(y.head())

print()

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print("Training Samples:", len(X_train))

print("Testing Samples :", len(X_test))

print()

print("Missing Values:")
print(df.isnull().sum())

print()

# ============================================================
# STEP 6: Feature Scaling
# ============================================================

print("=" * 60)
print("STEP 5: FEATURE SCALING")
print("=" * 60)

print()

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)

print("Feature scaling completed.")

print()


# ============================================================
# STEP 7: Build Neural Network
# ============================================================

print("=" * 60)
print("STEP 6: BUILDING DEEP LEARNING MODEL")
print("=" * 60)

print()


model = Sequential([

    # Input Layer
    Input(shape=(3,)),

    # Hidden Layer 1
    Dense(
        16,
        activation="relu"
    ),

    # Hidden Layer 2
    Dense(
        8,
        activation="relu"
    ),

    # Hidden Layer 3
    Dense(
        4,
        activation="relu"
    ),

    # Output Layer
    Dense(
        1,
        activation="sigmoid"
    )

])

# ============================================================
# STEP 8: Display Model
# ============================================================

print("Model Architecture:")

model.summary()

print()

# ============================================================
# STEP 9: Compile Model
# ============================================================

print("=" * 60)
print("STEP 7: COMPILING MODEL")
print("=" * 60)

print()


model.compile(

    optimizer="adam",

    loss="binary_crossentropy",

    metrics=["accuracy"]

)


print("Model compiled successfully.")

print()

# ============================================================
# STEP 10: Train Model
# ============================================================

print("=" * 60)
print("STEP 8: TRAINING MODEL")
print("=" * 60)

print()


history = model.fit(

    X_train_scaled,

    y_train,

    epochs=50,

    batch_size=8,

    validation_split=0.20,

    verbose=1

)


# ============================================================
# STEP 11: Evaluate Model
# ============================================================

print()

print("=" * 60)
print("STEP 9: MODEL EVALUATION")
print("=" * 60)

print()


test_loss, test_accuracy = model.evaluate(

    X_test_scaled,

    y_test,

    verbose=0

)


print(
    f"Test Loss     : {test_loss:.4f}"
)

print(
    f"Test Accuracy : {test_accuracy:.4f}"
)

print(
    f"Test Accuracy : {test_accuracy * 100:.2f}%"
)

print()


# ============================================================
# STEP 12: Predictions
# ============================================================

print("=" * 60)
print("STEP 10: MAKING PREDICTIONS")
print("=" * 60)

print()


probabilities = model.predict(

    X_test_scaled,

    verbose=0

)


# Convert probability into 0 or 1

predictions = (

    probabilities >= 0.5

).astype(int).flatten()


print("Predictions:")
print(predictions)

print()

print("Actual Values:")
print(y_test.values)

print()


# ============================================================
# STEP 13: Accuracy Score
# ============================================================

accuracy = accuracy_score(

    y_test,

    predictions

)


print("=" * 60)
print("ACCURACY")
print("=" * 60)

print()

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)

print()


# ============================================================
# STEP 14: Classification Report
# ============================================================

print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print()


report = classification_report(

    y_test,

    predictions,

    target_names=[
        "Fail",
        "Pass"
    ]

)

print(report)


# ============================================================
# STEP 15: Confusion Matrix
# ============================================================

print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print()


cm = confusion_matrix(

    y_test,

    predictions

)

print(cm)

print()


# ============================================================
# STEP 16: Save Model
# ============================================================

print("=" * 60)
print("STEP 11: SAVING MODEL")
print("=" * 60)

print()


model.save(

    "student_pass_fail_model.keras"

)

print(
    "Model saved as:"
)

print(
    "student_pass_fail_model.keras"
)

print()


# ============================================================
# STEP 17: Save Scaler
# ============================================================

joblib.dump(

    scaler,

    "scaler.pkl"

)

print(
    "Scaler saved as:"
)

print(
    "scaler.pkl"
)

print()


# ============================================================
# STEP 18: Test New Student
# ============================================================

print("=" * 60)
print("STEP 12: SAMPLE STUDENT PREDICTION")
print("=" * 60)

print()


# Sample Student

study_hours = 7

attendance = 85

previous_marks = 72


print(
    "Study Hours    :", study_hours
)

print(
    "Attendance     :", attendance
)

print(
    "Previous Marks :", previous_marks
)

print()


# Create input

new_student = pd.DataFrame(
    [[
        study_hours,
        attendance,
        previous_marks
    ]],
    columns=[
        "Study_Hours",
        "Attendance",
        "Previous_Marks"
    ]
)

new_student_scaled = scaler.transform(new_student)


# Predict

probability = model.predict(

    new_student_scaled,

    verbose=0

)[0][0]


print(
    f"Pass Probability: {probability * 100:.2f}%"
)

print()


# Final prediction

if probability >= 0.5:

    print("Prediction: PASS")

else:

    print("Prediction: FAIL")


print()


# ============================================================
# COMPLETE
# ============================================================

print("=" * 60)
print("MODEL TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)



