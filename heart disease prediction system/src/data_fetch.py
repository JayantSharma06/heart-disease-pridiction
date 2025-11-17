"""Download and save the UCI Cleveland Heart Disease processed dataset.
Saves CSV to `data/raw/heart_cleveland.csv` with header.
"""
import os
import requests
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
os.makedirs(RAW_DIR, exist_ok=True)
OUT_PATH = os.path.join(RAW_DIR, 'heart_cleveland.csv')

URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'

COLUMN_NAMES = [
    'age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal','target'
]


def download():
    print('Downloading dataset from UCI...')
    resp = requests.get(URL, timeout=30)
    resp.raise_for_status()
    raw = resp.text

    # Save raw text first
    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        f.write(','.join(COLUMN_NAMES) + '\n')
        for line in raw.strip().splitlines():
            # UCI uses ? for missing values; keep as is — pandas will parse
            f.write(line + '\n')

    print(f'Saved raw data to {OUT_PATH}')


if __name__ == '__main__':
    download()
