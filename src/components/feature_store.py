import os
import sys
import pandas as pd
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
import logging

load_dotenv()

if sys.version_info >= (3, 12):
    try:
        import types
        if 'imp' not in sys.modules:
            imp_module = types.ModuleType('imp')
            imp_module.find_module = lambda name, path=None: None
            imp_module.load_module = lambda name: __import__(name)
            sys.modules['imp'] = imp_module
    except Exception:
        pass

try:
    import hopsworks
    HOPSWORKS_AVAILABLE = True
except (ImportError, ModuleNotFoundError) as e:
    HOPSWORKS_AVAILABLE = False
    logging.warning(f"Hopsworks not available: {e}. Using CSV fallback.")

class FeatureStore:
    def __init__(self, use_hopsworks=False):
        self.use_hopsworks = use_hopsworks and HOPSWORKS_AVAILABLE
        try:
            from config import FEATURE_STORE_CSV_PATH
            self.csv_path = FEATURE_STORE_CSV_PATH
        except:
            self.csv_path = Path("notebook/data/feature_store.csv")
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        
        if self.use_hopsworks:
            try:
                api_key = os.getenv("HOPSWORKS_API_KEY", "")
                if not api_key:
                    logging.warning("HOPSWORKS_API_KEY not found. Using CSV fallback.")
                    self.use_hopsworks = False
                else:
                    project = hopsworks.login(api_key_value=api_key)
                    self.fs = project.get_feature_store()
                    self.project_name = project.name
                    logging.info(f"Connected to Hopsworks Feature Store: {self.project_name}")
            except Exception as e:
                logging.warning(f"Failed to connect to Hopsworks: {e}. Using CSV fallback.")
                self.use_hopsworks = False
        
        if not self.use_hopsworks:
            logging.info("Using CSV-based Feature Store")
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
    
    def compute_features(self, raw_data_df):
        if raw_data_df.empty:
            return pd.DataFrame()
        
        df = raw_data_df.copy()
        
        if 'datetime' not in df.columns:
            logging.error("datetime column not found in raw data")
            return pd.DataFrame()
        
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.sort_values('datetime').reset_index(drop=True)
        
        df['year'] = df['datetime'].dt.year
        df['month'] = df['datetime'].dt.month
        df['day'] = df['datetime'].dt.day
        df['hour'] = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        if 'ow_aqi' in df.columns:
            df['aqi_change_rate'] = df['ow_aqi'].diff().fillna(0)
            df['aqi_change_rate_pct'] = (df['ow_aqi'].pct_change() * 100).fillna(0)
            df['aqi_rolling_3h'] = df['ow_aqi'].rolling(window=3, min_periods=1).mean()
            df['aqi_rolling_24h'] = df['ow_aqi'].rolling(window=24, min_periods=1).mean()
        
        pollutant_cols = ['pm2_5', 'pm10', 'no2', 'so2', 'co', 'o3']
        for col in pollutant_cols:
            if col in df.columns:
                df[f'{col}_rolling_3h'] = df[col].rolling(window=3, min_periods=1).mean()
                df[f'{col}_rolling_24h'] = df[col].rolling(window=24, min_periods=1).mean()
        
        if 'ow_aqi' in df.columns:
            df['target_aqi'] = df['ow_aqi']
            df['target_aqi_category'] = df['target_aqi'].apply(self._get_aqi_category)
        
        return df
    
    def _get_aqi_category(self, aqi_value):
        if pd.isna(aqi_value):
            return None
        if aqi_value <= 50:
            return 1
        elif aqi_value <= 100:
            return 2
        elif aqi_value <= 200:
            return 3
        elif aqi_value <= 300:
            return 4
        else:
            return 5
    
    def store_features(self, features_df):
        if features_df.empty:
            logging.warning("Empty features dataframe, nothing to store")
            return False
        
        try:
            if self.use_hopsworks:
                return self._store_hopsworks(features_df)
            else:
                return self._store_csv(features_df)
        except Exception as e:
            logging.error(f"Error storing features: {e}")
            return False
    
    def _store_hopsworks(self, features_df):
        try:
            feature_group_name = "aqi_features"
            try:
                fg = self.fs.get_feature_group(name=feature_group_name, version=1)
                logging.info(f"Found existing feature group: {feature_group_name}")
            except Exception as e:
                logging.info(f"Creating new feature group: {feature_group_name}")
                fg = self.fs.create_feature_group(
                    name=feature_group_name,
                    version=1,
                    description="AQI prediction features for 3-day forecast",
                    primary_key=["datetime"],
                    event_time="datetime"
                )
                fg.save()
                fg = self.fs.get_feature_group(name=feature_group_name, version=1)
            
            features_to_insert = features_df.copy()
            if 'datetime' in features_to_insert.columns:
                features_to_insert['datetime'] = pd.to_datetime(features_to_insert['datetime'])
            
            fg.insert(
                features_to_insert, 
                write_options={
                    "start_offline_backfill": False,
                    "wait_for_job": True
                }
            )
            logging.info(f"Stored {len(features_df)} features in Hopsworks Feature Store")
            return True
        except Exception as e:
            logging.error(f"Error storing in Hopsworks: {e}")
            import traceback
            logging.error(traceback.format_exc())
            return False
    
    def _store_csv(self, features_df):
        try:
            if self.csv_path.exists():
                existing = pd.read_csv(self.csv_path, parse_dates=["datetime"])
                combined = pd.concat([existing, features_df]).drop_duplicates(
                    subset=["datetime"], keep="last"
                ).sort_values("datetime").reset_index(drop=True)
            else:
                combined = features_df.copy()
            
            combined.to_csv(self.csv_path, index=False)
            logging.info(f"Stored {len(features_df)} features in CSV ({len(combined)} total)")
            return True
        except Exception as e:
            logging.error(f"Error storing in CSV: {e}")
            return False
    
    def get_features(self, start_date=None, end_date=None):
        try:
            if self.use_hopsworks:
                return self._get_hopsworks(start_date, end_date)
            else:
                return self._get_csv(start_date, end_date)
        except Exception as e:
            logging.error(f"Error retrieving features: {e}")
            return pd.DataFrame()
    
    def _get_hopsworks(self, start_date=None, end_date=None):
        try:
            fg = self.fs.get_feature_group(name="aqi_features", version=1)
            query = fg.select_all()
            
            if start_date:
                if isinstance(start_date, str):
                    start_date = pd.to_datetime(start_date)
                query = query.filter(fg.datetime >= start_date)
            if end_date:
                if isinstance(end_date, str):
                    end_date = pd.to_datetime(end_date)
                query = query.filter(fg.datetime <= end_date)
            
            df = query.read()
            if 'datetime' in df.columns:
                df['datetime'] = pd.to_datetime(df['datetime'])
            logging.info(f"Retrieved {len(df)} features from Hopsworks")
            return df
        except Exception as e:
            logging.error(f"Error retrieving from Hopsworks: {e}")
            return pd.DataFrame()
    
    def _get_csv(self, start_date=None, end_date=None):
        try:
            if not self.csv_path.exists():
                logging.warning(f"Feature store CSV not found: {self.csv_path}")
                return pd.DataFrame()
            
            df = pd.read_csv(self.csv_path, parse_dates=["datetime"])
            
            if start_date:
                df = df[df['datetime'] >= pd.to_datetime(start_date)]
            if end_date:
                df = df[df['datetime'] <= pd.to_datetime(end_date)]
            
            df = df.sort_values("datetime").reset_index(drop=True)
            logging.info(f"Retrieved {len(df)} features from CSV")
            return df
        except Exception as e:
            logging.error(f"Error retrieving from CSV: {e}")
            return pd.DataFrame()

