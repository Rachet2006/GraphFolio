import os
from dotenv import load_dotenv

load_dotenv()

# --- Kite credentials ---
KITE_API_KEY = os.getenv("KITE_API_KEY")
KITE_API_SECRET = os.getenv("KITE_API_SECRET")
KITE_ACCESS_TOKEN = os.getenv("KITE_ACCESS_TOKEN")

# --- Data ---
START_DATE = "2018-01-01"
END_DATE = None  # None = today

RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"

PRICES_PATH = f"{RAW_DATA_DIR}/prices.parquet"
FUNDAMENTALS_PATH = f"{RAW_DATA_DIR}/fundamentals.parquet"
FEATURES_PATH = f"{PROCESSED_DATA_DIR}/features.parquet"
RETURNS_PATH = f"{PROCESSED_DATA_DIR}/returns.parquet"

NIFTY50_TICKERS_PATH = "data/nifty50_tickers.csv"
SECTOR_EDGES_PATH    = "data/sector_edges.csv"

# --- Graph ---
CORRELATION_THRESHOLD = 0.4
CORRELATION_WINDOW = 63  # trading days (~3 months)
REBALANCE_FREQ = "W-FRI"  # weekly, every Friday

# --- Model ---
NODE_FEATURES = 22  # 3 momentum + 1 beta + 1 logvol + 13 sector one-hot + 4 new (realized_vol, rsi_14, reversal_1w, price_sma_ratio)
GAT_HIDDEN = 64
GAT_HEADS = 4
DROPOUT = 0.3

# --- Portfolio ---
MAX_WEIGHT = 0.10  # 10% cap per stock

# --- Training ---
TRAIN_START = "2018-01-01"
TRAIN_END = "2022-12-31"
VAL_START = "2023-01-01"
VAL_END = "2023-12-31"
TEST_START = "2024-01-01"

LEARNING_RATE = 1e-3
FORWARD_RETURN_DAYS = 21  # ~1 month

# --- Dashboard ---
KITE_REDIRECT_URL = "http://localhost:8501"  # Streamlit default port
