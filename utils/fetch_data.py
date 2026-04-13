import yfinance as yf
import pandas as pd
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]

def company_mapping():
    return [
            {'stock': "HDFCBANK.NS", "broad_index" : "NIFTY_50", "sectoral_index" :  "NIFTY_BANK"},
            {'stock': "ICICIBANK.NS", "broad_index" : "NIFTY_50", "sectoral_index" :  "NIFTY_BANK"},
            {'stock': "AXISBANK.NS", "broad_index" : "NIFTY_50", "sectoral_index" :  "NIFTY_BANK"},
            {'stock': "SBIN.NS", "broad_index" : "NIFTY_50", "sectoral_index" :  "NIFTY_BANK"},
            {'stock': "KOTAKBANK.NS", "broad_index" : "NIFTY_50", "sectoral_index" :  "NIFTY_BANK"},
            {'stock': "BAJFINANCE.NS", "broad_index" : "NIFTY_50", "sectoral_index" :  "NIFTY_BANK"},
            {'stock': "BAJAJFINSV.NS", "broad_index" : "NIFTY_50", "sectoral_index" :  "NIFTY_BANK"},
            {'stock': "SBILIFE.NS", "broad_index" : "NIFTY_50", "sectoral_index" :  "NIFTY_BANK"},
            {'stock': "HDFCLIFE.NS", "broad_index" : "NIFTY_50", "sectoral_index" :  "NIFTY_BANK"},
            {'stock': "SHRIRAMFIN.NS", "broad_index" : "NIFTY_50", "sectoral_index" :  "NIFTY_BANK"},
            {'stock': "TCS.NS", "broad_index" : "NIFTY_100", "sectoral_index" :  "NIFTY_IT"},
            {'stock': "INFY.NS", "broad_index" : "NIFTY_100", "sectoral_index" :  "NIFTY_IT"},
            {'stock': "HCLTECH.NS", "broad_index" : "NIFTY_100", "sectoral_index" :  "NIFTY_IT"},
            {'stock': "WIPRO.NS", "broad_index" : "NIFTY_100", "sectoral_index" :  "NIFTY_IT"},
            {'stock': "TECHM.NS", "broad_index" : "NIFTY_100", "sectoral_index" :  "NIFTY_IT"},
            {'stock': "LTIM.NS", "broad_index" : "NIFTY_100", "sectoral_index" :  "NIFTY_IT"},
            {'stock': "PERSISTENT.NS", "broad_index" : "NIFTY_100", "sectoral_index" :  "NIFTY_IT"},
            {'stock': "COFORGE.NS", "broad_index" : "NIFTY_100", "sectoral_index" :  "NIFTY_IT"},
            {'stock': "MPHASIS.NS", "broad_index" : "NIFTY_100", "sectoral_index" :  "NIFTY_IT"},
            {"stock": "MARUTI.NS", "broad_index" :"NIFTY_500", "sectoral_index" : "NIFTY_AUTO"},
            {"stock": "M&M.NS", "broad_index" :"NIFTY_500", "sectoral_index" : "NIFTY_AUTO"},
            {"stock": "BAJAJ-AUTO.NS", "broad_index" :"NIFTY_500", "sectoral_index" : "NIFTY_AUTO"},
            {"stock": "HEROMOTOCO.NS", "broad_index" :"NIFTY_500", "sectoral_index" : "NIFTY_AUTO"},
            {"stock": "EICHERMOT.NS", "broad_index" :"NIFTY_500", "sectoral_index" : "NIFTY_AUTO"},
            {"stock": "TVSMOTOR.NS", "broad_index" :"NIFTY_500", "sectoral_index" : "NIFTY_AUTO"},
            {"stock": "ASHOKLEY.NS", "broad_index" :"NIFTY_500", "sectoral_index" : "NIFTY_AUTO"},
            {"stock": "BHARATFORG.NS", "broad_index" :"NIFTY_500", "sectoral_index" : "NIFTY_AUTO"},
            {"stock": "BOSCHLTD.NS", "broad_index" :"NIFTY_500", "sectoral_index" : "NIFTY_AUTO"},
            {"stock": "MOTHERSON.NS", "broad_index" :"NIFTY_500", "sectoral_index" : "NIFTY_AUTO"},
        ]

def final_fetch_company_data() -> pd.DataFrame:
    stock_list = [item['stock'] for item in company_mapping()]

    tickers = yf.Tickers(stock_list)
    data = tickers.history(start='2026-02-01', end='2026-04-10')

    data = data.stack(level=1)
    data = data.reset_index()

    data = data.drop(columns=['Dividends', 'Stock Splits'])

    data = data.rename(columns={'Ticker':'Company'})

    return data

def final_fetch_broad_index_data() -> pd.DataFrame:
    csv_1 = pd.read_csv(BASE_DIR / 'Stock-Volatility-Prediction-and-Risk-Classification/resources/Nifty50HistoricalData.csv')
    csv_2 = pd.read_csv(BASE_DIR / 'Stock-Volatility-Prediction-and-Risk-Classification/resources/Nifty100HistoricalData.csv')
    csv_4 = pd.read_csv(BASE_DIR / 'Stock-Volatility-Prediction-and-Risk-Classification/resources/Nifty500HistoricalData.csv')

    csv_1['Index'] = 'NIFTY_50'
    csv_2['Index'] = 'NIFTY_100'
    csv_4['Index'] = 'NIFTY_500'

    data = pd.concat([csv_1, csv_2, csv_4], ignore_index=True)

    data['Date'] = pd.to_datetime(data['Date'], format='%m/%d/%Y')
    
    data = data.drop(columns=['Vol.', 'Change %'])
    
    data = data.rename(columns={
                            'Price':'Close', 
                            })
    
    cols = [
        'Close',
        'Open',
        'High',
        'Low',
    ]

    data[cols] = (
        data[cols]
        .replace(['NaN', 'NAN', '', ' ', 'nan'], np.nan)
        .replace(',', '', regex=True)
        .astype(float)
    )

    data = data.dropna()

    return data

def final_fetch_sector_index_data() -> pd.DataFrame:
    csv_1 = pd.read_csv(BASE_DIR / 'Stock-Volatility-Prediction-and-Risk-Classification/resources/NiftyAutoHistoricalData.csv')
    csv_2 = pd.read_csv(BASE_DIR / 'Stock-Volatility-Prediction-and-Risk-Classification/resources/NiftyBankHistoricalData.csv')
    csv_4 = pd.read_csv(BASE_DIR / 'Stock-Volatility-Prediction-and-Risk-Classification/resources/NiftyITHistoricalData.csv')

    csv_1['Index'] = 'NIFTY_AUTO'
    csv_2['Index'] = 'NIFTY_BANK'
    csv_4['Index'] = 'NIFTY_IT'

    data = pd.concat([csv_1, csv_2, csv_4], ignore_index=True)

    data['Date'] = pd.to_datetime(data['Date'], format='%m/%d/%Y')

    data = data.drop(columns=['Vol.', 'Change %'])

    data = data.rename(columns={
                        'Price':'Close',
                    })

    cols = [
        'Close',
        'Open',
        'High',
        'Low',
    ]

    data[cols] = (
        data[cols]
        .replace(['NaN', 'NAN', '', ' ', 'nan'], np.nan)
        .replace(',', '', regex=True)
        .astype(float)
    )

    data = data.dropna()

    return data