
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Load data
df = pd.read_csv("data/raw/telco.csv")

# 2. Create reproducible splits
train_df, remaining_df = train_test_split(
    df,
    test_size=0.4,
    stratify=df["Churn"],
    random_state=42
)

valid_df, test_df = train_test_split(
    remaining_df,
    test_size=0.5,
    stratify=remaining_df["Churn"],
    random_state=42
)

# 3. Define the first two features
features = ["tenure", "MonthlyCharges"]

X_train = train_df[features]
X_valid = valid_df[features]

y_train = train_df["Churn"].map({"No": 0, "Yes": 1})
y_valid = valid_df["Churn"].map({"No": 0, "Yes": 1})

# 4. Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 5. Train majority-class baseline
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

# 6. Predict validation customers
model_predictions = model.predict(X_valid)
baseline_predictions = baseline.predict(X_valid)

# 7. Evaluate
for name, predictions in [
    ("Logistic Regression", model_predictions),
    ("Majority Baseline", baseline_predictions)
]:
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_valid, predictions))
    print("Confusion Matrix:")
    print(confusion_matrix(y_valid, predictions, labels=[0, 1]))

print("\nConfusion matrix labels: [0 = No churn, 1 = Yes churn]")
