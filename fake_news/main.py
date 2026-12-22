import pandas as pd
import joblib
from keras.src.callbacks import EarlyStopping

from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score
)

import tensorflow as tf
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential
from scipy.sparse import csr_matrix


df = pd.read_csv('dataset.csv')
print(df.head())

print()
print("*" * 60)
print("Rows and columns")
print(df.shape)

print()
print("*" * 60)
print("statistics")
print(df.describe())

print()
print("*" * 60)
print("data information")
print(df.info())

print()
print("*" * 60)
print("Duplicate values")
print(df.duplicated().sum())

print()
print("*" * 60)
print("missing values")
print(df.isnull().sum())

print()
print("*" * 60)

# Convert date column into datetime
df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce",
    format="mixed"
)

# Extract date features
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day

print(df.columns)

x = df[
    ['article_title', 'article_content', 'source',
     'date', 'location', 'year', 'month', 'day']
].copy()

# Handle missing values
for col in ['article_title', 'article_content', 'source', 'location']:
    x[col] = x[col].fillna('').astype(str)

# Encode target labels as integers
label = LabelEncoder()
y = label.fit_transform(df["labels"].fillna(""))

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# TF-IDF for article title
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
    strip_accents="unicode",
    lowercase=True
)

x_trained = tfidf.fit_transform(x_train['article_title'])
x_tested = tfidf.transform(x_test['article_title'])

# TF-IDF for article content
tfidf2 = TfidfVectorizer(
    stop_words="english",
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
    strip_accents="unicode",
    lowercase=True
)

x_trained_content = tfidf2.fit_transform(x_train['article_content'])
x_tested_content = tfidf2.transform(x_test['article_content'])

# Encode source
source_encoder = OneHotEncoder(handle_unknown='ignore')
x_train_source = source_encoder.fit_transform(x_train[['source']])
x_test_source = source_encoder.transform(x_test[['source']])

# Encode location
location_encoder = OneHotEncoder(handle_unknown='ignore')
x_train_location = location_encoder.fit_transform(x_train[['location']])
x_test_location = location_encoder.transform(x_test[['location']])

# Scale numeric date features, not the datetime column
date_columns = ['year', 'month', 'day']

date_imputer = SimpleImputer(strategy='median')
x_train_date = date_imputer.fit_transform(x_train[date_columns])
x_test_date = date_imputer.transform(x_test[date_columns])

date_coder = StandardScaler()
x_train_date = date_coder.fit_transform(x_train_date)
x_test_date = date_coder.transform(x_test_date)

# Combine all features
f_train = hstack([
    x_trained,
    x_trained_content,
    x_train_source,
    x_train_location,
    csr_matrix(x_train_date)
]).astype('float32')

f_test = hstack([
    x_tested,
    x_tested_content,
    x_test_source,
    x_test_location,
    csr_matrix(x_test_date)
]).astype('float32')

final_train = f_train.toarray()
final_test = f_test.toarray()

print()
print("*" * 60)
print("Training data:", final_train.shape)
print("Testing data:", final_test.shape)

# Build model with the actual feature count
model = Sequential([
    Input(shape=(final_train.shape[1],)),
    Dense(64, activation='relu'),
    Dense(16, activation='relu'),
    Dense(8, activation='relu'),
    Dense(4, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.summary()

print()
print("*" * 60)
print("Model compiler")

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print()
print("*" * 60)
print("Training the model")

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

model.fit(
    final_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)

print()
print("*" * 60)
print("Evaluating the model")

loss, acc = model.evaluate(final_test, y_test, verbose=0)

print("Test loss:", loss)
print("Test accuracy:", acc)

print()
print("*" * 60)

# Predict probabilities using processed test data
predictions_scaled = model.predict(final_test, verbose=0).ravel()
y_pred = (predictions_scaled >= 0.5).astype(int)

print("Prediction probabilities:", predictions_scaled)
print("Model predictions:", y_pred)

print()
print("*" * 60)
print("Confusion Matrix")
print(confusion_matrix(y_test, y_pred))

print()
print("*" * 60)
print("Classification Report")
print(classification_report(
    y_test,
    y_pred,

))

print()
print("*" * 60)
print("F1 Score")
print(f1_score(y_test, y_pred, zero_division=0))

print()
print("*" * 60)
print("Accuracy Score")
print(accuracy_score(y_test, y_pred))

print()
print("*" * 60)
print("Precision Score")
print(precision_score(y_test, y_pred, zero_division=0))

print()
print("*" * 60)
print("Recall Score")
print(recall_score(y_test, y_pred, zero_division=0))

# Save model and preprocessing objects
model.save('fake_news_model.keras')
joblib.dump(tfidf, 'tfidf_vectorizer.pkl')
joblib.dump(tfidf2, 'tfidf_content_vectorizer.pkl')
joblib.dump(source_encoder, 'source_encoder.pkl')
joblib.dump(location_encoder, 'location_encoder.pkl')
joblib.dump(date_imputer, 'date_imputer.pkl')
joblib.dump(date_coder, 'date_scaler.pkl')
joblib.dump(label, 'label_encoder.pkl')
