from pathlib import Path
import os
from dotenv import load_dotenv
load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "datasets"
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)
RAW_DIR = DATASET_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR = DATASET_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
BANK_DATASET = RAW_DIR / "bank_transactions.csv"
CREDIT_DATASET = RAW_DIR / "credit_card_customer_data.csv"
BANK_PROCESSED = PROCESSED_DIR / "bank_transactions_cleaned.parquet"
CREDIT_PROCESSED = PROCESSED_DIR / "credit_customers_cleaned.parquet"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")
GROQ_MODEL = os.getenv("GROQ_MODEL")
RANDOM_STATE = 42