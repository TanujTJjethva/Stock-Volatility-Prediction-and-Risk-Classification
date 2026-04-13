# do EDA, transformation, feature eng, etc here
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy.stats import kurtosis

PROJECT_ROOT = Path().resolve().parents[0]
sys.path.append(str(PROJECT_ROOT))

from utils.fetch_data import final_fetch_company_data
# from Experiments.data.fetch import final_fetch_company_data

df = final_fetch_company_data()

df = df.sort_values(by=['Company', 'Date'], ascending=True).reset_index(drop=True)

df = df.dropna()

group = df.groupby('Company')

df['price_std_dev_3'] = group['Close'].rolling(window=3, min_periods=3).std(ddof=1).reset_index(level=0, drop=True)
df['price_std_dev_7'] = group['Close'].rolling(window=7, min_periods=7).std(ddof=1).reset_index(level=0, drop=True)
df['price_std_dev_10'] = group['Close'].rolling(window=10, min_periods=10).std(ddof=1).reset_index(level=0, drop=True)
df['price_std_dev_15'] = group['Close'].rolling(window=15, min_periods=15).std(ddof=1).reset_index(level=0, drop=True)

df['volume_std_dev_3'] = group['Volume'].rolling(window=3, min_periods=3).std(ddof=1).reset_index(level=0, drop=True)
df['volume_std_dev_7'] = group['Volume'].rolling(window=7, min_periods=7).std(ddof=1).reset_index(level=0, drop=True)
df['volume_std_dev_10'] = group['Volume'].rolling(window=10, min_periods=10).std(ddof=1).reset_index(level=0, drop=True)
df['volume_std_dev_15'] = group['Volume'].rolling(window=15, min_periods=15).std(ddof=1).reset_index(level=0, drop=True)

df['price_log_3'] = group['Close'].transform(lambda x: np.log(x) - np.log(x.shift(3-1)))                     
df['price_log_7'] = group['Close'].transform(lambda x: np.log(x) - np.log(x.shift(7-1)))                     
df['price_log_10'] = group['Close'].transform(lambda x: np.log(x) - np.log(x.shift(10-1)))                     
df['price_log_15'] = group['Close'].transform(lambda x: np.log(x) - np.log(x.shift(15-1)))    

df['volume_log_3'] = group['Volume'].transform(lambda x: np.log(x) - np.log(x.shift(3-1)))                     
df['volume_log_7'] = group['Volume'].transform(lambda x: np.log(x) - np.log(x.shift(7-1)))                     
df['volume_log_10'] = group['Volume'].transform(lambda x: np.log(x) - np.log(x.shift(10-1)))                     
df['volume_log_15'] = group['Volume'].transform(lambda x: np.log(x) - np.log(x.shift(15-1)))                     

df['price_daily_return_3'] = group['Close'].transform(lambda x: (x / x.shift(3-1)) - 1)
df['price_daily_return_7'] = group['Close'].transform(lambda x: (x / x.shift(7-1)) - 1)
df['price_daily_return_10'] = group['Close'].transform(lambda x: (x / x.shift(10-1)) - 1)
df['price_daily_return_15'] = group['Close'].transform(lambda x: (x / x.shift(15-1)) - 1)

df['volume_daily_return_3'] = group['Volume'].transform(lambda x: (x / x.shift(3-1)) - 1)
df['volume_daily_return_7'] = group['Volume'].transform(lambda x: (x / x.shift(7-1)) - 1)
df['volume_daily_return_10'] = group['Volume'].transform(lambda x: (x / x.shift(10-1)) - 1)
df['volume_daily_return_15'] = group['Volume'].transform(lambda x: (x / x.shift(15-1)) - 1)

df['prev_close'] = group['Close'].shift(1)

tr1 = df['High'] - df['Low']
tr2 = (df['High'] - df['prev_close']).abs()
tr3 = (df['Low'] - df['prev_close']).abs()

df['price_tr'] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

df['price_atr_3'] = group['price_tr'].transform(
    lambda x: x.rolling(window=3, min_periods=3).mean()
)

df['price_atr_7'] = group['price_tr'].transform(
    lambda x: x.rolling(window=7, min_periods=7).mean()
)

df['price_atr_10'] = group['price_tr'].transform(
    lambda x: x.rolling(window=10, min_periods=10).mean()
)

df['price_atr_15'] = group['price_tr'].transform(
    lambda x: x.rolling(window=15, min_periods=15).mean()
)

df['price_mean_3'] = group['Close'].transform(lambda x: x.rolling(window=3, min_periods=3).mean())
df['price_mean_7'] = group['Close'].transform(lambda x: x.rolling(window=7, min_periods=7).mean())
df['price_mean_10'] = group['Close'].transform(lambda x: x.rolling(window=10, min_periods=10).mean())
df['price_mean_15'] = group['Close'].transform(lambda x: x.rolling(window=15, min_periods=15).mean())

df['volume_mean_3'] = group['Volume'].transform(lambda x: x.rolling(window=3, min_periods=3).mean())
df['volume_mean_7'] = group['Volume'].transform(lambda x: x.rolling(window=7, min_periods=7).mean())
df['volume_mean_10'] = group['Volume'].transform(lambda x: x.rolling(window=10, min_periods=10).mean())
df['volume_mean_15'] = group['Volume'].transform(lambda x: x.rolling(window=15, min_periods=15).mean())

df['hl_spread'] = df['High'] - df['Low']

df['price_hl_spread_mean_3'] = (group['hl_spread'].transform(lambda x: x.rolling(window=3, min_periods=3).mean()))
df['price_hl_spread_mean_7'] = (group['hl_spread'].transform(lambda x: x.rolling(window=7, min_periods=7).mean()))
df['price_hl_spread_mean_10'] = (group['hl_spread'].transform(lambda x: x.rolling(window=10, min_periods=10).mean()))
df['price_hl_spread_mean_15'] = (group['hl_spread'].transform(lambda x: x.rolling(window=15, min_periods=15).mean()))


df['price_returns'] = group['Close'].pct_change()

df['price_volatility_3'] = (group['price_returns'].transform(lambda x: x.rolling(window=3, min_periods=3).std()))
df['price_volatility_7'] = (group['price_returns'].transform(lambda x: x.rolling(window=7, min_periods=7).std()))
df['price_volatility_10'] = (group['price_returns'].transform(lambda x: x.rolling(window=10, min_periods=10).std()))
df['price_volatility_15'] = (group['price_returns'].transform(lambda x: x.rolling(window=15, min_periods=15).std()))

df['volume_returns'] = group['Volume'].pct_change()

df['volume_volatility_3'] = (group['volume_returns'].transform(lambda x: x.rolling(window=3, min_periods=3).std()))
df['volume_volatility_7'] = (group['volume_returns'].transform(lambda x: x.rolling(window=7, min_periods=7).std()))
df['volume_volatility_10'] = (group['volume_returns'].transform(lambda x: x.rolling(window=10, min_periods=10).std()))
df['volume_volatility_15'] = (group['volume_returns'].transform(lambda x: x.rolling(window=15, min_periods=15).std()))

df['price_percentage_change_3'] = (group['Close'].transform(lambda x: x / x.shift(3) - 1))
df['price_percentage_change_7'] = (group['Close'].transform(lambda x: x / x.shift(7) - 1))
df['price_percentage_change_10'] = (group['Close'].transform(lambda x: x / x.shift(10) - 1))
df['price_percentage_change_15'] = (group['Close'].transform(lambda x: x / x.shift(15) - 1))

df['volume_percentage_change_3'] = (group['Volume'].transform(lambda x: x / x.shift(3) - 1))
df['volume_percentage_change_7'] = (group['Volume'].transform(lambda x: x / x.shift(7) - 1))
df['volume_percentage_change_10'] = (group['Volume'].transform(lambda x: x / x.shift(10) - 1))
df['volume_percentage_change_15'] = (group['Volume'].transform(lambda x: x / x.shift(15) - 1))

df['price_ema_3'] = (group['Close'].transform(lambda x: x.ewm(min_periods=3, span=3, adjust=False).mean()))
df['price_ema_7'] = (group['Close'].transform(lambda x: x.ewm(min_periods=7, span=7, adjust=False).mean()))
df['price_ema_10'] = (group['Close'].transform(lambda x: x.ewm(min_periods=10, span=10, adjust=False).mean()))
df['price_ema_15'] = (group['Close'].transform(lambda x: x.ewm(min_periods=15, span=15, adjust=False).mean()))

df['volume_ema_3'] = (group['Volume'].transform(lambda x: x.ewm(min_periods=3, span=3, adjust=False).mean()))
df['volume_ema_7'] = (group['Volume'].transform(lambda x: x.ewm(min_periods=7, span=7, adjust=False).mean()))
df['volume_ema_10'] = (group['Volume'].transform(lambda x: x.ewm(min_periods=10, span=10, adjust=False).mean()))
df['volume_ema_15'] = (group['Volume'].transform(lambda x: x.ewm(min_periods=15, span=15, adjust=False).mean()))

df['price_sma_ratio_3'] = df['Close'] / df['price_mean_3']
df['price_sma_ratio_7'] = df['Close'] / df['price_mean_7']
df['price_sma_ratio_10'] = df['Close'] / df['price_mean_10']
df['price_sma_ratio_15'] = df['Close'] / df['price_mean_15']

df['volume_sma_ratio_3'] = df['Volume'] / df['volume_mean_3']
df['volume_sma_ratio_7'] = df['Volume'] / df['volume_mean_7']
df['volume_sma_ratio_10'] = df['Volume'] / df['volume_mean_10']
df['volume_sma_ratio_15'] = df['Volume'] / df['volume_mean_15']

def parkinson_vol(group):
    rs = (np.log(group['High'] / group['Low'])) ** 2
    return np.sqrt(rs.rolling(window=14, min_periods=14).mean() / (4 * np.log(2)))

df['parkinson_vol'] = group.apply(parkinson_vol).reset_index(level=0, drop=True)

def gk_vol(group):
    log_hl = np.log(group['High'] / group['Low'])
    log_co = np.log(group['Close'] / group['Open'])
    
    rs = 0.5 * log_hl**2 - (2*np.log(2)-1) * log_co**2
    return np.sqrt(rs.rolling(window=14, min_periods=14).mean())

df['gk_vol'] = group.apply(gk_vol).reset_index(level=0, drop=True)

def price_volume_corr(group):
    returns = group['Close'].pct_change()
    return returns.rolling(window=14, min_periods=14).corr(group['Volume'])

df['price_volume_corr'] = group.apply(price_volume_corr).reset_index(level=0, drop=True)

def rsi(group):
    delta = group['Close'].diff()
    
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    
    avg_gain = gain.rolling(window=14, min_periods=14).mean()
    avg_loss = loss.rolling(window=14, min_periods=14).mean()
    
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

df['rsi_14'] = group.apply(rsi).reset_index(level=0, drop=True)

def volume_zscore(group):
    mean = group['Volume'].rolling(window=14, min_periods=14).mean()
    std = group['Volume'].rolling(window=14, min_periods=14).std()
    return (group['Volume'] - mean) / std

df['volume_zscore'] = group.apply(volume_zscore).reset_index(level=0, drop=True)

def volume_spike_ratio(group):
    avg_vol = group['Volume'].rolling(14, min_periods=14).mean()
    return group['Volume'] / avg_vol

df['volume_spike_ratio'] = group.apply(volume_spike_ratio).reset_index(level=0, drop=True)

# Next day volatility (high, low, medium)
df['next_high'] = group['High'].shift(-1)
df['next_low'] = group['Low'].shift(-1)

df['volatility_pct'] = ((df['next_high'] - df['next_low']) / df['Close']) * 100

# Stable target
conditions = [
    (df['volatility_pct'] == 0),
    (df['volatility_pct'] > 0) & (df['volatility_pct'] <= 1),
    (df['volatility_pct'] > 1) & (df['volatility_pct'] <= 3),
    (df['volatility_pct'] > 3) & (df['volatility_pct'] <= 6),
    (df['volatility_pct'] > 6) & (df['volatility_pct'] <= 9),
    (df['volatility_pct'] > 9),
]

choices = [
    'medium',          # 0
    'low',             # 0–1
    'high',            # 1–3
    'higher',          # 3–6
    'highest',         # 6–9
    'extremely high'   # >9
]

df['target'] = np.select(conditions, choices, default='unknown')

df['day'] = df['Date'].dt.day
df['day_of_week'] = df['Date'].dt.weekday

df = df.drop(columns=['next_low', 'next_high', 'volatility_pct', 'volume_returns', 'price_returns', 'hl_spread', 'price_tr', 'prev_close', 'Close', 'High', 'Low', 'Open', 'Volume'])

# Replace both positive and negative infinity with NaN
df = df.replace([np.inf, -np.inf], np.nan, inplace=True)

df = df.dropna().reset_index(level=0, drop=True)

def export_company_data():
    return df
