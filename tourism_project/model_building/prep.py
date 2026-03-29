
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from huggingface_hub import HfApi, login

# Initialize API with token
api = HfApi(token=os.getenv("HF_TOKEN"))

# Correct dataset path
DATASET_PATH = "hf://datasets/Kaddy4613/visit-tourism-dataset/tourism.csv"

# Load dataset
df = pd.read_csv(DATASET_PATH)
print("Dataset loaded successfully.")

# -----------------------------
# DATA CLEANING
# -----------------------------

# Drop useless columns
df.drop(columns=["Unnamed: 0", "CustomerID"], inplace=True, errors='ignore')

# Handle missing values
df.fillna(df.median(numeric_only=True), inplace=True)

# Encode categorical variables (CRITICAL)
for col in df.select_dtypes(include='object').columns:
    df[col] = LabelEncoder().fit_transform(df[col])

# -----------------------------
# SPLIT DATA
# -----------------------------

target = "ProdTaken"

X = df.drop(target, axis=1)
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Combine (better for pipeline)
train_df = X_train.copy()
train_df[target] = y_train

test_df = X_test.copy()
test_df[target] = y_test

# Save
train_df.to_csv("train.csv", index=False)
test_df.to_csv("test.csv", index=False)

print("Train/Test created.")

# -----------------------------
# UPLOAD TO HF
# -----------------------------

for file in ["train.csv", "test.csv"]:
    print(f"Uploading {file}...")
    api.upload_file(
        path_or_fileobj=file,
        path_in_repo=file,
        repo_id="Kaddy4613/visit-tourism-dataset",
        repo_type="dataset",
    )

print("Upload complete.")
