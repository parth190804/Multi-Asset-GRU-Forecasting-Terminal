import os
import pickle
import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from tqdm import tqdm  # Live progress tracking wrapper

from src.processor import StockDataProcessor
from src.model import StockGRUModel

# Configure clean logging layout
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def print_box_header(title: str):
    """Prints a structured frame header in the console."""
    width = 65
    print("\n" + "=" * width)
    print(f"| {title.center(width - 4)} |")
    print("=" * width)

def main():
    print_box_header("PHASE 1 & 2: DATA PREPROCESSING")
    csv_file = "data/stock_prices.csv"
    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        logger.error(f"Data file missing at {csv_file}. Run scripts/download_data.py first.")
        return

    feature_columns_base = "Close"
    seq_len = 10
    
    processor = StockDataProcessor(sequence_length=seq_len)
    cleaned_df, resolved_target = processor.clean_and_prepare_data(df, target_col=feature_columns_base)
    
    input_features = [resolved_target, "SMA_5"]
    X, y = processor.build_sliding_windows(cleaned_df, feature_cols=input_features)
    
    # Convert vectors into floating-point execution Tensors
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    
    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    print_box_header("PHASE 3-4: DEEP LEARNING MODEL TRAINING")
    model = StockGRUModel(input_dim=len(input_features), hidden_dim=32, num_layers=2)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    
    epochs = 10
    model.train()
    
    print(f"Initializing GRU Network... Training running across {epochs} Epochs.\n")
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        
        # Wrapped dataloader inside tqdm for interactive live progress tracking bars
        progress_bar = tqdm(
            dataloader, 
            desc=f"➔ Epoch [{epoch+1:02d}/{epochs:02d}]", 
            bar_format="{desc}: {percentage:3.0f}% |{bar:25}| {n_fmt}/{total_fmt} Batches | Loss: {postfix}",
            leave=True
        )
        
        for batch_X, batch_y in progress_bar:
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            
            batch_loss = loss.item()
            epoch_loss += batch_loss * batch_X.size(0)
            
            # Dynamically update the loss score on the right side of the active progress bar
            progress_bar.set_postfix_str(f"{batch_loss:.6f}")
            
        avg_loss = epoch_loss / len(dataset)
        # Display summary row for the completed milestone loop
        print(f"   ✨ Status: Completed. Finalized Epoch Loss Trend: \033[92m{avg_loss:.6f}\033[0m\n")
        
    # Serialize pipeline weights and artifacts
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/gru_stock_model.pth")
    with open("models/scaler_processor.pkl", "wb") as f:
        pickle.dump(processor, f)
        
    print_box_header("PIPELINE STATE SECURED")
    logger.info("Model artifacts safely consolidated inside models/ directory.")

if __name__ == "__main__":
    main()