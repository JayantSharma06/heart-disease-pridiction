"""Load raw dataset, clean, encode, and provide train/test splits.
Saves processed train/test arrays to `data/processed/` if desired.
"""
import os
from typing import Tuple
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

ROOT = os.path.join(os.path.dirname(__file__), '..')
RAW_PATH = os.path.join(ROOT, 'data', 'raw', 'heart_cleveland.csv')
PROCESSED_DIR = os.path.join(ROOT, 'data', 'processed')
os.makedirs(PROCESSED_DIR, exist_ok=True)

NUMERIC_FEATURES = ['age','trestbps','chol','thalach','oldpeak']
CATEGORICAL_FEATURES = ['sex','cp','fbs','restecg','exang','slope','ca','thal']
TARGET = 'target'


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH, na_values='?')
    return df


def clean_and_split(test_size=0.2, random_state=42) -> Tuple:
    df = load_raw()

    # target: 0 = no disease, >0 = disease. Convert to binary
    df[TARGET] = df[TARGET].apply(lambda x: 1 if x > 0 else 0)

    # Drop rows with too many missing values (simple conservative approach)
    df = df.dropna()

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test


def build_preprocessing_pipeline() -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_pipeline, NUMERIC_FEATURES),
        ('cat', categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    return preprocessor


if __name__ == '__main__':
    X_train, X_test, y_train, y_test = clean_and_split()
    print('Train shape:', X_train.shape)
    print('Test shape :', X_test.shape)
    # Optionally save processed CSVs
    X_train.assign(target=y_train.values).to_csv(os.path.join(PROCESSED_DIR, 'train.csv'), index=False)
    X_test.assign(target=y_test.values).to_csv(os.path.join(PROCESSED_DIR, 'test.csv'), index=False)
    print('Saved processed CSVs to', PROCESSED_DIR)
