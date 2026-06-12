# 🌐 Institutional Multi-Asset Deep Learning Forecasting Terminal

A production-grade, end-to-end deep learning framework designed to forecast next-day closing prices for 50+ major global equities across US (NYSE/NASDAQ) and Indian (NSE) exchanges. Powered by a PyTorch Gated Recurrent Unit (GRU) network architecture using isolated per-ticker scaling to ensure absolute market realism.

---

## 🏗️ System Architecture & Repository Structure

This repository follows a strict production-level modular architecture layout:

```text
TASK5/
│
├── api/
│   └── app.py                 # Streamlit UI Interactive Web Terminal
│
├── data/
│   └── stock_prices.csv       # Automated 3-year historical dataset for 50 giants
│
├── deployment/
│   ├── Dockerfile             # Production container infrastructure setup
│   └── README.md              # Container orchestration instruction manual
│
├── docs/
│   └── model_specifications.md# Deep learning layers & mathematical spec sheets
│
├── models/
│   ├── gru_stock_model.pth    # Saved PyTorch neural network weights
│   └── scaler_processor.pkl   # Serialized isolated per-ticker scaling matrices
│
├── monitoring/
│   └── logger_config.py       # Live pipeline health & system telemetry monitor
│
├── notebooks/
│   └── 01_exploratory_analysis.ipynb # Prototyping & EDA data science notebook
│
├── src/
│   ├── model.py               # Pure PyTorch GRU Neural Network architecture
│   ├── processor.py           # Per-ticker temporal sequence engineering engine
│   ├── train.py               # Optimization loop over global asset matrices
│   └── inference.py           # Multi-scaler deep learning prediction pipeline
│
├── tests/
│   └── test_pipeline.py       # Automated integration matrix testing suite
│
├── docker-compose.yml         # Global environment container orchestrator
└── requirements.txt           # Verified framework dependencies profile


## How to Run & Deploy this project ##

# 1. Install all required framework dependencies
pip install -r requirements.txt

# 2. Pull 3 years of live daily historical records for all 50 global companies
python -m scripts.download_data

# 3. Clean datasets, apply isolated per-ticker scaling, and train the GRU network weights
python -m src.train

# 4. Run the automated pytest suite to verify data window tensor structures
python -m pytest -v

# 5. Launch the live Streamlit dashboard web interface locally
python -m streamlit run api/app.py

# ALTERNATIVE (Docker): Build environment layers and spin up the container service automatically
docker-compose up --build