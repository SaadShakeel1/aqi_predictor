import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY", "")

LATITUDE = float(os.getenv("LATITUDE", "0.0"))
LONGITUDE = float(os.getenv("LONGITUDE", "0.0"))

FETCH_DAYS = int(os.getenv("FETCH_DAYS", "90"))
DATA_OUTPUT_PATH = os.getenv("DATA_OUTPUT_PATH", "notebook/data/merged_aqi_data.csv")

USE_HOPSWORKS = os.getenv("USE_HOPSWORKS", "false").lower() == "true"
FEATURE_STORE_CSV_PATH = Path("notebook/data/feature_store.csv")

MODEL_DIR = Path("notebook/models")
OUTPUT_DIR = Path("notebook/output")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FEATURE_STORE_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

