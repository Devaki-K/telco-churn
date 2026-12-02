
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

from .data import NUMERIC_FEATURES, CATEGORICAL_FEATURES


def build_pipeline(classifier=None):

    if classifier is None:
        classifier = LogisticRegression(max_iter=1000)

    # Numeric preprocessing
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Categorical preprocessing
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    # Route columns to their respective transformations
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])

    # Combine preprocessing and classifier
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])

    return pipe
