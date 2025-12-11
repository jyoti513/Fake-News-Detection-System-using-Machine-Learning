import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load your new Indian dataset
print("Loading dataset...")
df = pd.read_csv('news_dataset.csv')

# 2. Rename columns to match what your project expects
# Old name -> New name
df = df.rename(columns={'text': 'Statement', 'label': 'Label'})

# 3. Convert Labels (REAL -> True, FAKE -> False)
label_map = {'REAL': True, 'FAKE': False}
df['Label'] = df['Label'].map(label_map)

# 4. Drop any empty rows (Data Cleaning)
df = df.dropna()

# 5. Split into Train (80%), Test (10%), and Validation (10%)
# This is standard Machine Learning practice to ensure accuracy.
train, temp = train_test_split(df, test_size=0.2, random_state=42)
valid, test = train_test_split(temp, test_size=0.5, random_state=42)

# 6. Save the files
train.to_csv('train.csv', index=False)
test.to_csv('test.csv', index=False)
valid.to_csv('valid.csv', index=False)

print("Success! Created train.csv, test.csv, and valid.csv ready for training.")
print(f"Training Data: {len(train)} articles")
print(f"Testing Data: {len(test)} articles")