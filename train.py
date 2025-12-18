import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import joblib

# Fake data (replace this with your house dataset later)
data = {
    "area": [1000, 1500, 2000, 2500, 3000],
    "bedrooms": [2, 3, 3, 4, 4],
    "price": [200000, 250000, 280000, 350000, 400000]
}
df = pd.DataFrame(data)

X = df[["area", "bedrooms"]]
y = df["price"]

# Train a simple model
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "house_model.pkl")
print("✅ Model saved as house_model.pkl")


