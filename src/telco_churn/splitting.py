from sklearn.model_selection import train_test_split


def create_splits(df, seed=42):
    """
    Create reproducible stratified train, validation and test sets.

    Allocation:
        Training:   60%
        Validation: 20%
        Test:       20%
    """

    train_df, remaining_df = train_test_split(
        df,
        test_size=0.4,
        stratify=df["Churn"],
        random_state=seed,
    )

    valid_df, test_df = train_test_split(
        remaining_df,
        test_size=0.5,
        stratify=remaining_df["Churn"],
        random_state=seed,
    )

    return train_df, valid_df, test_df