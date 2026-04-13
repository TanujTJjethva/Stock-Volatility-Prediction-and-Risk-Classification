from pathlib import Path
import numpy as np
from flask import jsonify
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
from utils.volatility_risk_level.final_optimized_data import export_final_data

def predictRisk():
    df = export_final_data()

    df = df.groupby('Company').nth(-2).reset_index()
    # df = df.groupby('Company').tail(1)    # because last row target is unkown

    X = df.drop(columns=['target'])

    # Load model
    model = joblib.load('Stock-Volatility-Prediction-and-Risk-Classification/models/volatility_risk_level/risk_volatile_model.pkl')

    # Predict
    predictions = model.predict(X)

    # Load label encoder
    decode_class = joblib.load('Stock-Volatility-Prediction-and-Risk-Classification/models/volatility_risk_level/risk_volatile_label_encoder.pkl')

    # Attach predictions to output
    df['predicted_volatility'] = decode_class.inverse_transform(predictions)

    return jsonify(df.to_dict(orient='records'))