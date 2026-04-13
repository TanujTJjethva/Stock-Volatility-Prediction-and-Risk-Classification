from flask import Blueprint
from pathlib import Path

api_bp = Blueprint('main_api', __name__)

BASE_DIR = Path(__file__).resolve().parents[2]

from services.stock_volatility import predictVolatility
from services.stock_volatility_risk_level import predictRisk

@api_bp.route('/volatility', methods=['POST'])
def volatility():
    return predictVolatility()

@api_bp.route('/risk_volatility', methods=['POST'])
def risk_volatility():
    return predictRisk()