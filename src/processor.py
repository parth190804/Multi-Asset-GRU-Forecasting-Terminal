import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

class StockDataProcessor:
    def __init__(self, sequence_length: int = 10):
        self.sequence_length = sequence_length
        # Dictionary to store isolated scalers for every single company
        self.ticker_scalers = {}

    def clean_and_prepare_data(self, df: pd.DataFrame, target_col: str = "Close"):
        df_cleaned = df.copy()
        df_cleaned['Date'] = pd.to_datetime(df_cleaned['Date'])
        
        # Calculate individual technical baselines per stock
        df_cleaned['SMA_5'] = df_cleaned.groupby('Ticker')[target_col].transform(lambda x: x.rolling(window=5).mean())
        df_cleaned = df_cleaned.dropna().reset_index(drop=True)
        
        # Create empty placeholder columns for normalized data
        df_cleaned['Close_scaled'] = 0.0
        df_cleaned['SMA_5_scaled'] = 0.0
        
        # Isolate scaling per company ticker
        for ticker, group in df_cleaned.groupby('Ticker'):
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_values = scaler.fit_transform(group[[target_col, 'SMA_5']])
            
            # Save the specific mathematical settings for this exact ticker
            self.ticker_scalers[ticker] = scaler
            
            # Map values back into the main data table frame
            df_cleaned.loc[group.index, ['Close_scaled', 'SMA_5_scaled']] = scaled_values
            
        return df_cleaned, "Close_scaled"

    def build_sliding_windows(self, df: pd.DataFrame, feature_cols: list):
        X, y = [], []
        for ticker, group in df.groupby('Ticker'):
            feature_data = group[feature_cols].values
            for i in range(len(feature_data) - self.sequence_length):
                X.append(feature_data[i : i + self.sequence_length])
                y.append(feature_data[i + self.sequence_length, 0]) # Target close is the first feature
                
        return np.array(X), np.array(y)