
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the original dataset
df = pd.read_csv("data/raw/telco.csv")

# First split: 60% training, 40% remaining
train_df, remaining_df = train_test_split(
    df,
    test_size=0.4,
    stratify=df["Churn"],
    random_state=42
)

# Second split: divide remaining 40% equally
valid_df, test_df = train_test_split(
    remaining_df,
    test_size=0.5,
    stratify=remaining_df["Churn"],
    random_state=42
)

# Display split sizes
print("Training:", len(train_df))
print("Validation:", len(valid_df))
print("Test:", len(test_df))

# Check customer ID overlap
train_ids = set(train_df["customerID"])
valid_ids = set(valid_df["customerID"])
test_ids = set(test_df["customerID"])

print("Train-validation overlap:", len(train_ids & valid_ids))
print("Train-test overlap:", len(train_ids & test_ids))
print("Validation-test overlap:", len(valid_ids & test_ids))

# Display churn distribution
for name, split in [
    ("Training", train_df),
    ("Validation", valid_df),
    ("Test", test_df)
]:
    print(f"\n{name} churn distribution:")
    print(split["Churn"].value_counts(normalize=True))
