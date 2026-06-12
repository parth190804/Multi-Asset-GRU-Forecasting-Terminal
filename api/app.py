import sys
import os
import streamlit as strl
import numpy as np
import pandas as pd

# Force clean workspace paths
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.inference import StockInferencePipeline

strl.set_page_config(page_title="Global Equities Terminal", layout="wide")

strl.title("🌐 Institutional Multi-Asset Deep Learning Terminal")
strl.markdown("Authentic next-day market forecasting leveraging an isolated-scaling GRU sequence pipeline.")
strl.markdown("---")

@strl.cache_resource
def load_pipeline():
    try:
        return StockInferencePipeline()
    except Exception:
        return None

pipeline = load_pipeline()

@strl.cache_data
def load_market_data():
    try:
        df = pd.read_csv("data/stock_prices.csv")
        df['Date'] = pd.to_datetime(df['Date'])
        return df
    except Exception:
        return None

market_df = load_market_data()

if pipeline is None or market_df is None:
    strl.error("⚠️ Pipeline structural elements missing. Please complete data download and model training steps.")
else:
    available_tickers = sorted(market_df['Ticker'].unique())
    
    strl.sidebar.header("🕹️ Global Exchange Asset Selector")
    selected_ticker = strl.sidebar.selectbox(f"Select Asset Profile ({len(available_tickers)} Total):", available_tickers)
    
    ticker_history = market_df[market_df['Ticker'] == selected_ticker].sort_values(by='Date').tail(14).copy()
    ticker_history['SMA_5'] = ticker_history['Close'].rolling(window=5).mean()
    ticker_history = ticker_history.dropna().tail(10).reset_index(drop=True)
    
    presentation_df = pd.DataFrame({
        "Trading Date": ticker_history['Date'].dt.strftime('%Y-%m-%d'),
        "True Close Price": np.round(ticker_history['Close'].values, 2),
        "Technical SMA_5": np.round(ticker_history['SMA_5'].values, 2)
    })
    
    col1, col2 = strl.columns([1, 1])
    
    with col1:
        strl.subheader(f"📋 Live Market Data Registry: {selected_ticker}")
        strl.dataframe(presentation_df, width='stretch', hide_index=True)
        
    with col2:
        strl.subheader("🔮 Neural Execution Panel")
        latest_true_close = ticker_history['Close'].iloc[-1]
        
        strl.markdown(f"Current Session Benchmark Value: **${latest_true_close:,.2f}**")
        strl.markdown("---")
        
        if strl.button(f"Generate Authentic Forecast for {selected_ticker}", type="primary", width='stretch'):
            with strl.spinner("Running deep pattern vector extraction layers..."):
                compiled_sequence = ticker_history[['Close', 'SMA_5']].values.tolist()
                
                # FIXED: Passing both arguments to satisfy src/inference.py requirements!
                predicted_price = pipeline.predict_next_price(compiled_sequence, selected_ticker)
                
                strl.balloons()
                strl.markdown("### 🎯 Forecasting Results Summary")
                
                res_box1, res_box2 = strl.columns(2)
                res_box1.metric(label="Current Closing Price", value=f"${latest_true_close:,.2f}")
                res_box2.metric(
                    label="GRU Model Next-Day Forecast", 
                    value=f"${predicted_price:,.2f}",
                    delta=f"{((predicted_price - latest_true_close)/latest_true_close)*100:+.2f}% Expected Drift"
                )