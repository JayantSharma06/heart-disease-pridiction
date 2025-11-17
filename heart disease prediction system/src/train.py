"""Train a RandomForest pipeline and save it to `models/rf_pipeline.joblib`"""
import os
from joblib import dump

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from preprocess import clean_and_split, build_preprocessing_pipeline

ROOT = os.path.join(os.path.dirname(__file__), '..')
MODEL_DIR = os.path.join(ROOT, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, 'rf_pipeline.joblib')


def train(random_state=42):
    X_train, X_test, y_train, y_test = clean_and_split()

    preprocessor = build_preprocessing_pipeline()

    clf = RandomForestClassifier(n_estimators=100, random_state=random_state)

    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('clf', clf)
    ])

    print('Training model...')
    pipe.fit(X_train, y_train)

    dump(pipe, MODEL_PATH)
    print(f'Saved trained pipeline to {MODEL_PATH}')


if __name__ == '__main__':
    train()
