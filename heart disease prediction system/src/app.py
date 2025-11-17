"""Small Flask app to serve the web frontend and provide a /predict API.
Run: python src/app.py
"""
import os
import json
from flask import Flask, request, jsonify, send_from_directory, abort
from joblib import load

ROOT = os.path.join(os.path.dirname(__file__), '..')
MODELDIR = os.path.join(ROOT, 'models')
# prefer a final pipeline name if available
MODEL_PATHS = [os.path.join(MODELDIR, 'final_pipeline.joblib'), os.path.join(MODELDIR, 'rf_pipeline.joblib')]
MODEL_PATH = next((p for p in MODEL_PATHS if os.path.exists(p)), None)

# Default sample used to fill missing fields (keeps consistent with src/predict.py)
DEFAULT_SAMPLE = {
    'age':63,'sex':1,'cp':3,'trestbps':145,'chol':233,'fbs':1,'restecg':0,'thalach':150,'exang':0,'oldpeak':2.3,'slope':0,'ca':0,'thal':1
}

app = Flask(__name__, static_folder=os.path.join(ROOT, 'web'), static_url_path='')

model = None
if MODEL_PATH:
    try:
        model = load(MODEL_PATH)
        print('Loaded model from', MODEL_PATH)
    except Exception as e:
        print('Failed to load model:', e)
else:
    print('No trained model found in models/. Please run src/train.py to create one.')


@app.route('/')
def index():
    return app.send_static_file('index.html')


@app.route('/predict', methods=['POST'])
def predict_api():
    if model is None:
        return ('Model not available. Train model first (run python src/train.py).', 503)

    try:
        payload = request.get_json(force=True)
    except Exception:
        return ('Invalid JSON payload', 400)

    if not isinstance(payload, dict):
        return ('Payload must be a JSON object with feature keys', 400)

    # Fill missing keys with DEFAULT_SAMPLE
    sample = DEFAULT_SAMPLE.copy()
    for k, v in payload.items():
        if k in sample:
            sample[k] = v

    # Convert to single-row DataFrame using pandas if model expects it
    try:
        import pandas as pd
        df = pd.DataFrame([sample])
        pred = int(model.predict(df)[0])
        prob = None
        try:
            prob = float(model.predict_proba(df)[:,1][0])
        except Exception:
            prob = None
        return jsonify({'prediction': pred, 'probability': prob, 'input': sample})
    except Exception as e:
        return (f'Prediction failed: {e}', 500)


if __name__ == '__main__':
    # Run server on localhost:5000
    app.run(host='0.0.0.0', port=5000, debug=True)
