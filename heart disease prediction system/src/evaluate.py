"""Load a saved pipeline and evaluate on test set. Prints classification metrics and saves a small JSON report."""
import os
import json
from joblib import load
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from preprocess import clean_and_split

ROOT = os.path.join(os.path.dirname(__file__), '..')
MODEL_PATH = os.path.join(ROOT, 'models', 'rf_pipeline.joblib')
REPORT_PATH = os.path.join(ROOT, 'models', 'evaluation_report.json')


def evaluate():
    pipe = load(MODEL_PATH)
    X_train, X_test, y_train, y_test = clean_and_split()

    preds = pipe.predict(X_test)
    probs = None
    try:
        probs = pipe.predict_proba(X_test)[:, 1]
    except Exception:
        pass

    metrics = {
        'accuracy': float(accuracy_score(y_test, preds)),
        'precision': float(precision_score(y_test, preds)),
        'recall': float(recall_score(y_test, preds)),
        'f1': float(f1_score(y_test, preds)),
    }
    if probs is not None:
        try:
            metrics['roc_auc'] = float(roc_auc_score(y_test, probs))
        except Exception:
            metrics['roc_auc'] = None

    print('Evaluation metrics:')
    for k, v in metrics.items():
        print(f' - {k}: {v}')

    with open(REPORT_PATH, 'w') as f:
        json.dump(metrics, f, indent=2)
    print('Saved evaluation report to', REPORT_PATH)


if __name__ == '__main__':
    evaluate()
