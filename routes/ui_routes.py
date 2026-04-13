from flask import Blueprint
from pathlib import Path
from flask import render_template

ui_bp = Blueprint('main_ui', __name__)

BASE_DIR = Path(__file__).resolve().parents[2]

from config import env_type

@ui_bp.route('/')
def index():
    version_data = {
        'Data': "example",
    }

    return render_template('dashboard.html', version_data=version_data)