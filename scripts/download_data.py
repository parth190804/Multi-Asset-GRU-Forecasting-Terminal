import os
import logging
import yfinance as yf
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def fetch_historical_dataset():
    # A robust basket of 50 major US and Indian market leaders
    tickers = [
        # --- US Equities ---
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "BRK-B", "JPM", "V",
        "DIS", "NFLX", "MS", "AMD", "INTC", "CSCO", "PEP", "KO", "XOM", "COST",
        # --- Indian Equities (NSE) ---
        "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS", 
        "BHARTIARTL.NS", "SBIN.NS", "LTIM.NS", "BAJFINANCE.NS", "HINDUNILVR.NS",
        "ITC.NS", "LT.NS", "AXISBANK.NS", "KOTAKBANK.NS", "TITAN.NS",
        "ULTRACEMCO.NS", "POWERGRID.NS", "NTPC.NS", "M&M.NS", "TATAMOTORS.NS",
        # --- Other Global Giants ---
        "TSM", "ASML", "NVO", "SAP", "BABA", "TM", "BP", "HSBC", "SONY", "SPOT"
    ]
    
    target_dir = "data"
    target_path = os.path.join(target_dir, "stock_prices.csv")
    
    try:
        os.makedirs(target_dir, exist_ok=True)
        logger.info(f"Downloading authentic market data for {len(tickers)} global giants...")
        
        # Download 3 years of data to ensure the model has deep history to learn stability
        raw_data = yf.download(tickers, period="3y", interval="1d")
        
        close_prices = raw_data['Close'].reset_index()
        melted_data = close_prices.melt(id_vars=["Date"], var_name="Ticker", value_name="Close")
        melted_data = melted_data.dropna().sort_values(by=["Ticker", "Date"]).reset_index(drop=True)
        
        melted_data.to_csv(target_path, index=False)
        logger.info(f"Successfully secured {len(melted_data)} historical rows for {len(tickers)} stocks.")
        
    except Exception as e:
        logger.error(f"Download pipeline failed: {str(e)}")
        raise e

if __name__ == "__main__":
    fetch_historical_dataset()