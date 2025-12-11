import pandas as pd
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

print("============================================")
print("      STARTING MODEL TRAINING (INDIAN DATA) ")
print("============================================")

# 1. Load the Data
print("\n[1] Loading Datasets...")
try:
    train_news = pd.read_csv('train.csv')
    test_news = pd.read_csv('test.csv')
    valid_news = pd.read_csv('valid.csv')
    print(f"    - Training Data: {len(train_news)} rows")
    print(f"    - Testing Data:  {len(test_news)} rows")
except FileNotFoundError:
    print("Error: CSV files not found. Please upload train.csv, test.csv, valid.csv")
    exit()

# 2. Data Cleaning (Crucial for Valid Answers)
# We drop any rows that are empty (NaN) so the model doesn't get confused.
train_news = train_news.dropna(subset=['Statement', 'Label'])
test_news = test_news.dropna(subset=['Statement', 'Label'])

# 3. Define the Pipeline (The Brain)
# TfidfVectorizer: Converts words to numbers (ignoring common words like 'the', 'is')
# LogisticRegression: The math that decides True vs False
print("\n[2] Building Pipeline...")
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_df=0.7)),
    ('clf', LogisticRegression(n_jobs=1, C=1e5))
])

# 4. Train the Model
print("\n[3] Training Model (This may take a moment)...")
pipeline.fit(train_news['Statement'], train_news['Label'])
print("    - Training Complete.")

# 5. Evaluate Performance (The "Valid Answer" Check)
print("\n[4] Validating Model Performance...")
predictions = pipeline.predict(test_news['Statement'])
acc = accuracy_score(test_news['Label'], predictions)

print(f"    - TEST ACCURACY: {acc*100:.2f}%")
print("\n    - DETAILED REPORT:")
print(classification_report(test_news['Label'], predictions))

# 6. Save the Model
print("\n[5] Saving to 'final_model.sav'...")
with open('final_model.sav', 'wb') as f:
    pickle.dump(pipeline, f)
print("    - Success! Your new Indian Model is ready.")
print("============================================")