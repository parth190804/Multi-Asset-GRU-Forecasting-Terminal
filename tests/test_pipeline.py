import os
import pytest
import numpy as np
import pandas as pd
from src.processor import StockDataProcessor
from src.inference import StockInferencePipeline

def test_data_processor_isolated_scaling():
    """
    Requirement Test 1: Verifies that the multi-ticker data processor 
    correctly isolates scaling parameters and doesn't leak dimensions.
    """
    # Create fake mock data for two completely different value dimensions
    mock_data = pd.DataFrame({
        "Date": pd.date_range(start="2026-01-01", periods=10).tolist() * 2,
        "Ticker": ["AAPL"] * 10 + ["TCS.NS"] * 10,
        "Close": [150.0 + i for i in range(10)] + [3500.0 + (i * 10) for i in range(10)]
    })
    
    processor = StockDataProcessor(sequence_length=3)
    df_cleaned, target_col = processor.clean_and_prepare_data(mock_data)
    
    # 1. Assert that individual tickers received separate scalers
    assert "AAPL" in processor.ticker_scalers
    assert "TCS.NS" in processor.ticker_scalers
    
    # 2. Assert that all scaled numbers sit perfectly in the deep learning safe zone (0 to 1)
    assert df_cleaned["Close_scaled"].min() >= 0.0
    assert df_cleaned["Close_scaled"].max() <= 1.0

def test_sliding_window_matrix_dimensions():
    """
    Requirement Test 2: Verifies that the window generation logic constructs 
    the exact dimensional tensor shapes required by our GRU layers.
    """
    mock_processed_data = pd.DataFrame({
        "Ticker": ["AAPL"] * 15,
        "Close_scaled": [0.1 * i for i in range(15)],
        "SMA_5_scaled": [0.1 * i for i in range(15)]
    })
    
    processor = StockDataProcessor(sequence_length=10)
    X, y = processor.build_sliding_windows(mock_processed_data, ["Close_scaled", "SMA_5_scaled"])
    
    # Shape must be: (Samples, Sequence_Length=10, Features=2)
    assert X.ndim == 3
    assert X.shape[1] == 10
    assert X.shape[2] == 2
    assert len(X) == len(y)

def test_inference_pipeline_execution():
    """
    Requirement Test 3: Verifies that the inference model accurately 
    returns a single floating-point forecast metric.
    """
    # Only execute this test if the model weights have been generated 
    if not os.path.exists("models/gru_stock_model.pth"):
        pytest.skip("Model weights file not found. Skipping live evaluation.")
        
    pipeline = StockInferencePipeline()
    # Create a 10-day history window block matching a realistic matrix
    mock_sequence = [[180.0, 178.0] for _ in range(10)]
    
    predicted_value = pipeline.predict_next_price(mock_sequence, "AAPL")
    
    assert isinstance(predicted_value, float)
    assert not np.isnan(predicted_value)