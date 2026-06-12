import torch
import numpy as np
import pickle
import os
from src.model import StockGRUModel

class StockInferencePipeline:
    def __init__(self, model_path: str = "models/gru_stock_model.pth", scaler_path: str = "models/scaler_processor.pkl"):
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            raise FileNotFoundError("Pipeline files missing. Run training loop first.")
            
        with open(scaler_path, "rb") as f:
            self.processor = pickle.load(f)
            
        self.model = StockGRUModel(input_dim=2, hidden_dim=32, num_layers=2)
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()

    def predict_next_price(self, last_10_days_data: list, ticker: str) -> float:
        raw_window = np.array(last_10_days_data)
        
        # Verify that the isolated multi-scaler dictionary exists
        if not hasattr(self.processor, 'ticker_scalers') or ticker not in self.processor.ticker_scalers:
            raise ValueError(f"Ticker '{ticker}' was not found in the trained multi-scaler memory.")
            
        ticker_scaler = self.processor.ticker_scalers[ticker]
        
        # Safe normalized scaling
        scaled_window = ticker_scaler.transform(raw_window)
        input_tensor = torch.tensor(scaled_window, dtype=torch.float32).unsqueeze(0)
        
        with torch.no_grad():
            scaled_prediction = self.model(input_tensor).item()
            
        # Reverse scaling perfectly back to real currency numbers
        dummy_row = np.zeros((1, 2))
        dummy_row[0, 0] = scaled_prediction
        unscaled_prediction = ticker_scaler.inverse_transform(dummy_row)[0, 0]
        
        return float(unscaled_prediction)