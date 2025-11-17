"""Load pipeline and predict for a single sample provided as JSON string or from example.
Example usage (PowerShell):
python src/predict.py --sample "{\"age\":63,\"sex\":1,\"cp\":3,\"trestbps\":145,\"chol\":233,\"fbs\":1,\"restecg\":0,\"thalach\":150,\"exang\":0,\"oldpeak\":2.3,\"slope\":0,\"ca\":0,\"thal\":1}"
"""
import os
import json
import ast
import argparse
from joblib import load
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), '..')
MODEL_PATH = os.path.join(ROOT, 'models', 'rf_pipeline.joblib')

DEFAULT_SAMPLE = {
    'age':63,'sex':1,'cp':3,'trestbps':145,'chol':233,'fbs':1,'restecg':0,'thalach':150,'exang':0,'oldpeak':2.3,'slope':0,'ca':0,'thal':1
}


def predict(sample: dict):
    pipe = load(MODEL_PATH)
    df = pd.DataFrame([sample])
    pred = pipe.predict(df)[0]
    prob = None
    try:
        prob = float(pipe.predict_proba(df)[:,1][0])
    except Exception:
        prob = None
    return pred, prob


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample', type=str, help='JSON string for one sample')
    args = parser.parse_args()

    if args.sample:
        s = args.sample
        # Try strict JSON first, then fall back to safe Python literal parsing
        try:
            sample = json.loads(s)
        except Exception:
            try:
                # Accept Python dict literal format (single quotes) safely
                sample = ast.literal_eval(s)
                if not isinstance(sample, dict):
                    raise ValueError('Provided sample is not a mapping')
            except Exception:
                # Last resort: try to coerce single quotes to double quotes and parse
                try:
                    sample = json.loads(s.replace("'", '"'))
                except Exception:
                    raise ValueError(
                        'Could not parse --sample. Provide a JSON object string (double-quoted) '
                        "or a Python dict literal. Example (PowerShell):\n"
                        "--sample '{\"age\":63,\"sex\":1,\"cp\":3,...}'"
                    )
    else:
        sample = DEFAULT_SAMPLE

    pred, prob = predict(sample)
    print('Input sample:', sample)
    print('Predicted target (1 = heart disease present):', int(pred))
    if prob is not None:
        print('Predicted probability of disease:', prob)
