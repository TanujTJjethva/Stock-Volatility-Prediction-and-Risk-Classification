from pathlib import Path
import numpy as np
from flask import jsonify
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
from utils.volatility_optimized_data import export_final_data

def predictVolatility():
    df = export_final_data()
    df = df.groupby('Company').tail(1)

    X = df.drop(columns=['target'])

    # Load model
    model = joblib.load('Stock-Volatility-Prediction-and-Risk-Classification/models/volatility_prediction/stock_volatile_model.pkl')

    # Predict
    predictions = model.predict(X)

    # Attach predictions to output
    df['predicted_volatility'] = predictions

    return jsonify(df.to_dict(orient='records'))