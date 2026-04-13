# do EDA, transformation, feature eng, etc here
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

PROJECT_ROOT = Path().resolve().parents[0]
sys.path.append(str(PROJECT_ROOT))

from utils.volatility_risk_level.model_optimized import export_company_data
from utils.volatility_risk_level.broad_index_optimized import export_broad_index_data
from utils.volatility_risk_level.sector_index_optimized import export_sector_index_data
from utils.fetch_data import company_mapping

company_df = export_company_data()
broad_index_df = export_broad_index_data()
sector_index_df = export_sector_index_data()
mapping_data = company_mapping()

broad_index_df = broad_index_df.add_prefix('broad_')
sector_index_df = sector_index_df.add_prefix('sector_')

mapping_df = pd.DataFrame(company_mapping())

company = pd.merge(company_df, mapping_df, left_on='Company', right_on='stock', how='left')

df = pd.merge(
    company,
    broad_index_df,
    left_on=['Date', 'broad_index'],
    right_on=['broad_Date', 'broad_Index'],
    how='left'
)

df = pd.merge(
    df,
    sector_index_df,
    left_on=['Date', 'sectoral_index'],
    right_on=['sector_Date', 'sector_Index'],
    how='left'
)

df = df.dropna().reset_index(level=0, drop=True)

df = df.drop(columns=['Date','broad_Date', 'sector_Date', 'stock', 'broad_index', 'sectoral_index'])

def export_final_data():
    return df