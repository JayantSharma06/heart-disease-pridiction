# Heart Disease Prediction — Mini Project

This mini project demonstrates a simple heart disease prediction pipeline using the UCI Cleveland Heart Disease dataset and scikit-learn.

Contents
- `data/` — raw and processed data (created by scripts)
- `src/` — Python scripts: data download, preprocessing, training, evaluation and prediction
- `models/` — saved trained model(s)
- `notebooks/EDA.ipynb` — exploratory data analysis notebook

Quickstart
1. Create a virtual environment and install dependencies:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Download data:

```powershell
python src/data_fetch.py
```

3. Train the model:

```powershell
python src/train.py
```

4. Evaluate:

```powershell
python src/evaluate.py
```

5. Use the predictor:

```powershell
python src/predict.py --sample "{\"age\":63,\"sex\":1,\"cp\":3,\"trestbps\":145,\"chol\":233,\"fbs\":1,\"restecg\":0,\"thalach\":150,\"exang\":0,\"oldpeak\":2.3,\"slope\":0,\"ca\":0,\"thal\":1}"
```

Notes
- The scripts use the UCI dataset source. Missing values are handled conservatively (drop or simple imputation).
- The training pipeline saves a full sklearn `Pipeline` (preprocessing + model) to `models/rf_pipeline.joblib`.

If you'd like, I can also run the training here (if you want me to run scripts), or add hyperparameter tuning and a Dockerfile next.

Home page
---------

A simple static home page was added at `web/index.html` with basic project links and usage instructions. To preview it locally from the project root run:


API server (interactive homepage)
--------------------------------

To enable the interactive homepage (send form inputs and get live predictions) run the Flask server which serves the frontend and a `/predict` API. The server will attempt to load a trained pipeline from `models/final_pipeline.joblib` or `models/rf_pipeline.joblib`.

```powershell
# create venv and install deps (once)
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# run the server from project root
python src/app.py

# open http://localhost:5000 in your browser
```

If you do not have a trained model yet, run:

```powershell
python src/data_fetch.py
python src/train.py
```
This will produce `models/rf_pipeline.joblib` which `src/app.py` will load automatically.