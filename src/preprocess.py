import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

# Load raw data
df = pd.read_csv("data/raw/wine.csv")
y = df["target"]
X = df.drop(columns=["target"])

# Split first
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)  # Use same scaler

# Save processed data
df_train = pd.DataFrame(X_train_scaled, columns=X.columns)
df_train["target"] = y_train.reset_index(drop=True)

df_test = pd.DataFrame(X_test_scaled, columns=X.columns)
df_test["target"] = y_test.reset_index(drop=True)

# Create folder and save
os.makedirs("data/processed", exist_ok=True)
df_train.to_csv("data/processed/train.csv", index=False)
df_test.to_csv("data/processed/test.csv", index=False)

print("Processed data created.")
