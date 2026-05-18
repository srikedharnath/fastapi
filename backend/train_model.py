import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression


data = {
    "hours_studied": [1, 2, 3, 4, 5, 6, 7, 8],
    "attendance": [50, 55, 60, 65, 70, 80, 85, 90],
    "pass": [0, 0, 0, 0, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

print("Training Data:")
print(df)


X = df[["hours_studied", "attendance"]]
y = df["pass"]


model = LogisticRegression()
model.fit(X, y)


joblib.dump(model, "model.pkl")

print("✅ Logistic Regression model saved as model.pkl")