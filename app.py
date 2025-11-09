import streamlit as st
from dotenv import load_dotenv
import pandas as pd

load_dotenv()
import joblib
from pathlib import Path
from datetime import datetime, timedelta
import warnings
import matplotlib.pyplot as plt
import numpy as np
warnings.filterwarnings('ignore')

try:
    from src.components.aqi_alerts import check_aqi_alerts, AQIALertSystem
    ALERTS_AVAILABLE = True
except ImportError:
    ALERTS_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
st.set_page_config(
    page_title="AQI Forecast",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .aqi-gauge {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
    }
    .day-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

MODEL_DIR = Path("models")
NOTEBOOK_MODEL_DIR = Path("notebook/models")

AQI_CATEGORIES = {
    1: {"name": "Good", "color": "aqi-good", "range": "0-50", "description": "Air quality is satisfactory"},
    2: {"name": "Satisfactory", "color": "aqi-satisfactory", "range": "51-100", "description": "Acceptable air quality"},
    3: {"name": "Moderate", "color": "aqi-moderate", "range": "101-200", "description": "Sensitive people may experience minor breathing discomfort"},
    4: {"name": "Poor", "color": "aqi-poor", "range": "201-300", "description": "Everyone may begin to experience health effects"},
    5: {"name": "Very Poor", "color": "aqi-very-poor", "range": ">300", "description": "Health alert: everyone may experience serious health effects"}
}

CLASS_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
INV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}

@st.cache_resource
def load_models():
    try:
        from src.components.model_registry import ModelRegistry
        registry = ModelRegistry(use_mlflow=False)  # Use local registry
        
        classifier = registry.get_model("aqi_classifier")
        regressor = registry.get_model("aqi_regressor")
        scaler = registry.get_model("scaler")
        reg_scaler = registry.get_model("reg_scaler")
        
        if all([classifier, regressor, scaler, reg_scaler]):
            return classifier, regressor, scaler, reg_scaler
    except Exception as e:
        pass  # Fallback to local files
    
    missing_files = []
    
    classifier_path = None
    regressor_path = None
    scaler_path = None
    reg_scaler_path = None
    
    if (MODEL_DIR / "final_classifier.pkl").exists():
        classifier_path = MODEL_DIR / "final_classifier.pkl"
    elif (NOTEBOOK_MODEL_DIR / "final_classifier.pkl").exists():
        classifier_path = NOTEBOOK_MODEL_DIR / "final_classifier.pkl"
    else:
        missing_files.append("final_classifier.pkl")
    
    if (MODEL_DIR / "final_regressor.pkl").exists():
        regressor_path = MODEL_DIR / "final_regressor.pkl"
    elif (NOTEBOOK_MODEL_DIR / "final_regressor.pkl").exists():
        regressor_path = NOTEBOOK_MODEL_DIR / "final_regressor.pkl"
    else:
        missing_files.append("final_regressor.pkl")
    
    if (MODEL_DIR / "scaler.pkl").exists():
        scaler_path = MODEL_DIR / "scaler.pkl"
    elif (NOTEBOOK_MODEL_DIR / "scaler.pkl").exists():
        scaler_path = NOTEBOOK_MODEL_DIR / "scaler.pkl"
    else:
        missing_files.append("scaler.pkl")
    
    if (MODEL_DIR / "reg_scaler.pkl").exists():
        reg_scaler_path = MODEL_DIR / "reg_scaler.pkl"
    elif (NOTEBOOK_MODEL_DIR / "reg_scaler.pkl").exists():
        reg_scaler_path = NOTEBOOK_MODEL_DIR / "reg_scaler.pkl"
    else:
        missing_files.append("reg_scaler.pkl")
    
    if missing_files:
        return None, None, None, None
    
    try:
        classifier = joblib.load(classifier_path)
        regressor = joblib.load(regressor_path)
        scaler = joblib.load(scaler_path)
        reg_scaler = joblib.load(reg_scaler_path)
        return classifier, regressor, scaler, reg_scaler
    except Exception as e:
        error_msg = str(e)
        if "BitGenerator" in error_msg or "numpy.random" in error_msg:
            import logging
            logging.error(f"Model compatibility issue: Models were saved with different numpy version. Please retrain models.")
        else:
            import logging
            logging.error(f"Error loading models: {e}")
        return None, None, None, None

@st.cache_data
def load_historical_data(use_hopsworks=False):
    try:
        from src.components.feature_store import FeatureStore
        fs = FeatureStore(use_hopsworks=use_hopsworks)
        df = fs.get_features()
        if not df.empty:
            df = df.sort_values("datetime").reset_index(drop=True)
            return df
        
        csv_paths = [
            Path("notebook/data/merged_aqi_data.csv"),
            Path("data/merged_aqi_data.csv")
        ]
        for csv_path in csv_paths:
            if csv_path.exists():
                df = pd.read_csv(csv_path, parse_dates=["datetime"])
                df = df.sort_values("datetime").reset_index(drop=True)
                return df
        return pd.DataFrame()
    except Exception as e:
        return pd.DataFrame()

def calculate_aqi_change_rate(df):
    if 'ow_aqi' not in df.columns or len(df) < 2:
        return df
    
    df = df.sort_values('datetime').reset_index(drop=True)
    df['aqi_change_rate'] = df['ow_aqi'].diff().fillna(0)
    df['aqi_change_rate_pct'] = (df['ow_aqi'].pct_change() * 100).fillna(0)
    return df

def forecast_pollutants(historical_df, hours=72):
    if historical_df.empty:
        return pd.DataFrame()
    
    now = datetime.now()
    forecast_data = []
    recent_data = historical_df.tail(336).copy()
    
    if recent_data.empty:
        return pd.DataFrame()
    
    if 'ow_aqi' in recent_data.columns:
        recent_data = calculate_aqi_change_rate(recent_data)
    
    recent_data['hour'] = recent_data['datetime'].dt.hour
    recent_data['day_of_week'] = recent_data['datetime'].dt.dayofweek
    recent_data['month'] = recent_data['datetime'].dt.month
    
    pollutant_cols = ['co', 'no', 'no2', 'o3', 'so2', 'pm2_5', 'pm10', 'nh3']
    
    for i in range(hours):
        forecast_time = now + timedelta(hours=i)
        forecast_time_pd = pd.Timestamp(forecast_time)
        hour = forecast_time_pd.hour
        day_of_week = forecast_time_pd.dayofweek
        month = forecast_time_pd.month
        
        forecast_row = {'datetime': forecast_time}
        
        for col in pollutant_cols:
            if col not in recent_data.columns:
                forecast_row[col] = 0
                continue
            
            similar = recent_data[
                (recent_data['hour'] == hour) & 
                (recent_data['day_of_week'] == day_of_week)
            ]
            
            if len(similar) < 3:
                similar = recent_data[recent_data['hour'] == hour]
            
            if len(similar) < 3:
                similar = recent_data
            
            if len(similar) > 0:
                last_24h = recent_data.tail(24)
                if len(last_24h) > 1:
                    trend = (last_24h[col].iloc[-1] - last_24h[col].iloc[0]) / len(last_24h)
                    base_value = similar[col].median()
                    forecast_value = base_value + (trend * i * 0.5)
                else:
                    forecast_value = similar[col].median()
                
                forecast_value = max(0, forecast_value)
            else:
                forecast_value = recent_data[col].median() if len(recent_data) > 0 else 0
            
            forecast_row[col] = forecast_value
        
        forecast_data.append(forecast_row)
    
    return pd.DataFrame(forecast_data)

def get_aqi_category(aqi_value):
    """Convert AQI value to category"""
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

def predict_aqi_batch(features_df, classifier, regressor, scaler, reg_scaler):
    feature_cols = ['co', 'no', 'no2', 'o3', 'so2', 'pm2_5', 'pm10', 'nh3', 'year', 'month', 'day', 'hour']
    X = features_df[feature_cols].values
    
    X_scaled = scaler.transform(X)
    class_preds = classifier.predict(X_scaled)
    
    X_reg_scaled = reg_scaler.transform(X)
    reg_preds = regressor.predict(X_reg_scaled)
    
    results = features_df[['datetime']].copy()
    results['predicted_aqi'] = reg_preds
    results['aqi_category'] = [get_aqi_category(aqi) for aqi in reg_preds]
    results['predicted_class'] = [INV_CLASS_MAP[int(cp)] for cp in class_preds]
    results['category_name'] = [AQI_CATEGORIES[cat]["name"] for cat in results['aqi_category']]
    
    for col in ['co', 'no', 'no2', 'o3', 'so2', 'pm2_5', 'pm10', 'nh3']:
        if col in features_df.columns:
            results[col] = features_df[col].values
    
    return results


def get_aqi_color(aqi):
    """Get color based on AQI value"""
    if aqi <= 50:
        return '#00e400'  # Green
    elif aqi <= 100:
        return '#ffff00'  # Yellow
    elif aqi <= 200:
        return '#ff7e00'  # Orange
    elif aqi <= 300:
        return '#ff0000'  # Red
    else:
        return '#8f3f97'  # Purple

def create_chart(results_df):
    """Create AQI time series chart"""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(results_df['datetime'], results_df['predicted_aqi'], 
             linewidth=2.5, color='#667eea', marker='o', markersize=4)
    ax.axhline(y=50, color='green', linestyle='--', alpha=0.3, linewidth=1)
    ax.axhline(y=100, color='yellow', linestyle='--', alpha=0.3, linewidth=1)
    ax.axhline(y=200, color='orange', linestyle='--', alpha=0.3, linewidth=1)
    ax.axhline(y=300, color='red', linestyle='--', alpha=0.3, linewidth=1)
    ax.fill_between(results_df['datetime'], results_df['predicted_aqi'], alpha=0.15, color='#667eea')
    ax.set_ylabel('AQI', fontsize=11, fontweight='bold')
    ax.set_title('3-Day AQI Forecast Trend', fontsize=13, fontweight='bold', pad=10)
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.tick_params(axis='x', rotation=45, labelsize=9)
    ax.tick_params(axis='y', labelsize=9)
    plt.tight_layout()
    return fig

def main():
    classifier, regressor, scaler, reg_scaler = load_models()
    if classifier is None:
        st.error("Models not found or incompatible. Please retrain models by running:")
        st.code("python src\\pipeline\\training_pipeline.py", language="bash")
        st.info("Models should be in either `models/` or `notebook/models/` directory")
        st.warning("If models exist but fail to load, they may have been saved with a different numpy version. Retraining will fix this.")
        st.stop()
    
    historical_df = load_historical_data(use_hopsworks=True)
    if historical_df.empty:
        st.error("No data available.")
        st.stop()
    
    forecast_pollutants_df = forecast_pollutants(historical_df, hours=72)
    if forecast_pollutants_df.empty:
        st.error("Could not generate forecast.")
        st.stop()
    
    forecast_pollutants_df['year'] = forecast_pollutants_df['datetime'].dt.year
    forecast_pollutants_df['month'] = forecast_pollutants_df['datetime'].dt.month
    forecast_pollutants_df['day'] = forecast_pollutants_df['datetime'].dt.day
    forecast_pollutants_df['hour'] = forecast_pollutants_df['datetime'].dt.hour
    
    required_cols = ['co', 'no', 'no2', 'o3', 'so2', 'pm2_5', 'pm10', 'nh3']
    for col in required_cols:
        if col not in forecast_pollutants_df.columns:
            forecast_pollutants_df[col] = 0
        forecast_pollutants_df[col] = forecast_pollutants_df[col].fillna(0)
    
    if 'aqi_change_rate' not in forecast_pollutants_df.columns:
        historical_with_aqi = historical_df.copy()
        if 'ow_aqi' in historical_with_aqi.columns:
            historical_with_aqi = calculate_aqi_change_rate(historical_with_aqi)
            historical_with_aqi['hour'] = historical_with_aqi['datetime'].dt.hour
            avg_change_rate = historical_with_aqi.groupby('hour')['aqi_change_rate'].mean().to_dict()
            forecast_pollutants_df['aqi_change_rate'] = forecast_pollutants_df['hour'].map(avg_change_rate).fillna(0)
        else:
            forecast_pollutants_df['aqi_change_rate'] = 0
    
    forecast_results = predict_aqi_batch(forecast_pollutants_df, classifier, regressor, scaler, reg_scaler)
    
    if 'datetime' in forecast_results.columns:
        if 'year' not in forecast_results.columns:
            forecast_results['year'] = forecast_results['datetime'].dt.year
        if 'month' not in forecast_results.columns:
            forecast_results['month'] = forecast_results['datetime'].dt.month
        if 'day' not in forecast_results.columns:
            forecast_results['day'] = forecast_results['datetime'].dt.day
        if 'hour' not in forecast_results.columns:
            forecast_results['hour'] = forecast_results['datetime'].dt.hour
    
    forecast_results = forecast_results.sort_values('datetime').reset_index(drop=True)
    forecast_results['aqi_change_rate'] = forecast_results['predicted_aqi'].diff().fillna(0)
    forecast_results['aqi_change_rate_pct'] = (forecast_results['predicted_aqi'].pct_change() * 100).fillna(0)
    
    now = datetime.now()
    end_time = now + timedelta(hours=72)
    forecast_results = forecast_results[
        (forecast_results['datetime'] >= now) & 
        (forecast_results['datetime'] <= end_time)
    ].head(72)
    
    if forecast_results.empty:
        st.error("No forecast data available.")
        st.stop()
    
    # Title
    st.markdown('<h1 style="text-align: center; margin-bottom: 1rem;">🌬️ Air Quality Forecast</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #666; margin-bottom: 2rem;">Next 3 Days Forecast</p>', unsafe_allow_html=True)
    
    # Current AQI Gauge
    current_aqi = forecast_results.iloc[0]['predicted_aqi']
    current_category = forecast_results.iloc[0]['category_name']
    aqi_color = get_aqi_color(current_aqi)
    
    # Get AQI change rate
    current_change_rate = forecast_results.iloc[0].get('aqi_change_rate', 0)
    current_change_pct = forecast_results.iloc[0].get('aqi_change_rate_pct', 0)
    change_direction = "↑" if current_change_rate > 0 else "↓" if current_change_rate < 0 else "→"
    change_color = "#ff0000" if current_change_rate > 5 else "#00e400" if current_change_rate < -5 else "#666"
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, {aqi_color} 0%, {aqi_color}dd 100%);
                    padding: 2rem; border-radius: 15px; text-align: center; color: white; margin-bottom: 2rem;">
            <h2 style="margin: 0; font-size: 3rem; font-weight: bold;">{current_aqi:.0f}</h2>
            <p style="margin: 0.5rem 0 0 0; font-size: 1.2rem;">{current_category}</p>
            <p style="margin: 0.5rem 0 0 0; font-size: 0.9rem; color: rgba(255,255,255,0.9);">
                Change: <span style="color: {change_color};">{change_direction} {abs(current_change_rate):.1f}</span>
                ({current_change_pct:+.1f}%)
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Enhanced AQI Alerts Section
    if ALERTS_AVAILABLE:
        st.markdown("### 🚨 AQI Alert System")
        
        # Check for AQI alerts
        try:
            # Get current AQI and forecast data
            current_aqi_value = float(current_aqi)
            forecast_aqi_values = forecast_results['predicted_aqi'].tolist()
            
            # Check for alerts
            alerts_triggered = check_aqi_alerts(current_aqi_value, timestamp=datetime.now())
            
            if alerts_triggered:
                alert_system = AQIALertSystem()
                
                # Display active alerts
                st.markdown("#### 🚨 Active Alerts")
                for alert in alerts_triggered:
                    # AlertLevel enum values are strings, so check by name
                    is_severe = alert.alert_level.name in ['HIGH', 'CRITICAL']
                    alert_color = '#ff0000' if is_severe else '#ff6600'
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, {alert_color}15 0%, {alert_color}25 100%);
                                padding: 1rem; border-radius: 10px; border-left: 5px solid {alert_color};
                                margin-bottom: 1rem;">
                        <h5 style="margin: 0 0 0.5rem 0; color: {alert_color}; font-size: 1.1rem;">
                            {alert.alert_level.name.replace('_', ' ').title()}
                        </h5>
                        <p style="margin: 0; color: #333; font-size: 0.9rem;">
                            <strong>Rule:</strong> {alert.rule_name}<br>
                            <strong>Current AQI:</strong> {alert.aqi_value:.0f}<br>
                            <strong>Message:</strong> {alert.message}<br>
                            <strong>Triggered at:</strong> {alert.timestamp.strftime('%Y-%m-%d %H:%M:%S')}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if alert.alert_level.name in ['HIGH', 'CRITICAL']:
                        st.warning("⚠️ **Health Recommendations:**")
                        st.write("• Avoid outdoor activities, especially for sensitive groups")
                        st.write("• Keep windows closed and use air purifiers indoors")
                        st.write("• Wear N95 masks if going outside is necessary")
                        st.write("• Monitor for respiratory symptoms")
            else:
                st.success("✅ No active AQI alerts - Air quality is within safe limits")
                
        except Exception as e:
            st.error(f"Error checking AQI alerts: {str(e)}")
    
    high_aqi_periods = forecast_results[forecast_results['aqi_category'] >= 4]
    if not high_aqi_periods.empty:
        st.markdown("### ⚠️ Health Alerts")
        alert_color = '#ff0000'
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, {alert_color}15 0%, {alert_color}25 100%);
                    padding: 1.5rem; border-radius: 10px; border-left: 5px solid {alert_color};
                    margin-bottom: 1.5rem;">
            <h4 style="margin: 0 0 0.5rem 0; color: {alert_color}; font-size: 1.2rem;">⚠️ High AQI Detected</h4>
            <p style="margin: 0; color: #333;">
                <strong>{len(high_aqi_periods)} hours</strong> over the next 3 days have AQI ≥ 200 (Poor/Very Poor).
                Sensitive groups should limit outdoor activities during these periods.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        worst_periods = high_aqi_periods.nlargest(3, 'predicted_aqi')
        st.markdown("**Worst Periods:**")
        for idx, row in worst_periods.iterrows():
            period_time = row['datetime'].strftime('%Y-%m-%d %H:00')
            st.markdown(f"""
            <div style="background: #fff5f5; padding: 0.8rem; border-radius: 8px; margin-bottom: 0.5rem;
                        border-left: 3px solid {alert_color};">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-weight: bold; color: #333;">{period_time}</span>
                    <span style="font-weight: bold; color: {alert_color}; font-size: 1.1rem;">
                        AQI: {row['predicted_aqi']:.0f} ({row['category_name']})
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("### Current Pollutant Levels")
    pollutant_cols = ['pm2_5', 'pm10', 'no2', 'so2', 'co', 'o3']
    pollutant_names = {'pm2_5': 'PM2.5', 'pm10': 'PM10', 'no2': 'NO₂', 'so2': 'SO₂', 'co': 'CO', 'o3': 'O₃'}
    pollutant_units = {'pm2_5': 'µg/m³', 'pm10': 'µg/m³', 'no2': 'µg/m³', 'so2': 'µg/m³', 'co': 'µg/m³', 'o3': 'µg/m³'}
    
    pollutant_thresholds = {
        'pm2_5': 25,
        'pm10': 50,
        'no2': 25,
        'so2': 20,
        'co': 10000,
        'o3': 100
    }
    
    cols = st.columns(6)
    current_data = forecast_results.iloc[0]
    for idx, col_name in enumerate(pollutant_cols):
        if col_name in current_data:
            value = current_data[col_name]
            unit = pollutant_units.get(col_name, '')
            threshold = pollutant_thresholds.get(col_name, float('inf'))
            
            # Determine if pollutant is high
            # CO is in µg/m³ in the data, threshold is 10000 µg/m³ (10 mg/m³ WHO guideline)
            is_high = value > threshold
            card_color = '#ffcccc' if is_high else 'white'
            border_color = '#ff0000' if is_high else 'transparent'
            
            with cols[idx]:
                st.markdown(f"""
                <div style="background: {card_color}; padding: 1rem; border-radius: 10px; 
                            box-shadow: 0 2px 4px rgba(0,0,0,0.1); text-align: center;
                            border: 2px solid {border_color};">
                    <p style="margin: 0; font-size: 0.9rem; color: #666;">{pollutant_names[col_name]}</p>
                    <p style="margin: 0.5rem 0 0 0; font-size: 1.3rem; font-weight: bold; 
                              color: {'#ff0000' if is_high else '#333'};">
                        {value:.1f}
                    </p>
                    <p style="margin: 0; font-size: 0.7rem; color: #999;">{unit}</p>
                    {f'<p style="margin: 0.3rem 0 0 0; font-size: 0.7rem; color: #ff0000; font-weight: bold;">⚠️ High</p>' if is_high else ''}
                </div>
                """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown("### 3-Day Forecast")
    forecast_results['date'] = forecast_results['datetime'].dt.date
    forecast_results['hour'] = forecast_results['datetime'].dt.hour
    unique_dates = sorted(forecast_results['date'].unique())[:3]
    
    day_cols = st.columns(3)
    
    for idx, date in enumerate(unique_dates):
        day_data = forecast_results[forecast_results['date'] == date].copy()
        day_name = day_data['datetime'].iloc[0].strftime('%A')
        day_date = day_data['datetime'].iloc[0].strftime('%B %d')
        avg_aqi = day_data['predicted_aqi'].mean()
        day_color = get_aqi_color(avg_aqi)
        
        with day_cols[idx]:
            st.markdown(f"""
            <div style="background: white; padding: 1.5rem; border-radius: 15px; 
                        box-shadow: 0 4px 6px rgba(0,0,0,0.1); margin-bottom: 1rem; border-top: 4px solid {day_color};">
                <h3 style="margin: 0 0 0.5rem 0; color: #333; font-size: 1.3rem;">{day_name}</h3>
                <p style="margin: 0 0 1rem 0; color: #666; font-size: 0.9rem;">{day_date}</p>
                <div style="background: {day_color}15; padding: 1rem; border-radius: 10px; text-align: center; margin-bottom: 1rem;">
                    <p style="margin: 0; color: #666; font-size: 0.8rem;">Average AQI</p>
                    <p style="margin: 0.3rem 0 0 0; color: {day_color}; font-size: 2rem; font-weight: bold;">{avg_aqi:.0f}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Time periods
            def get_time_period(hour):
                if 6 <= hour < 12:
                    return "Morning"
                elif 12 <= hour < 18:
                    return "Afternoon"
                elif 18 <= hour < 22:
                    return "Evening"
                else:
                    return "Night"
            
            day_data['period'] = day_data['hour'].apply(get_time_period)
            periods = ['Morning', 'Afternoon', 'Evening', 'Night']
            
            for period in periods:
                period_data = day_data[day_data['period'] == period]
                if not period_data.empty:
                    period_avg = period_data['predicted_aqi'].mean()
                    period_color = get_aqi_color(period_avg)
                    
                    st.markdown(f"""
                    <div style="background: {period_color}10; padding: 0.8rem; border-radius: 8px; 
                                margin-bottom: 0.5rem; border-left: 3px solid {period_color};">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span style="font-weight: bold; color: #333;">{period}</span>
                            <span style="font-weight: bold; color: {period_color}; font-size: 1.1rem;">{period_avg:.0f}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            
            fig, ax = plt.subplots(figsize=(4, 2.5))
            ax.plot(day_data['hour'], day_data['predicted_aqi'], 
                     linewidth=2, color=day_color, marker='o', markersize=3)
            ax.fill_between(day_data['hour'], day_data['predicted_aqi'], alpha=0.2, color=day_color)
            ax.set_xlabel('Hour', fontsize=8)
            ax.set_ylabel('AQI', fontsize=8)
            ax.set_title('Hourly Forecast', fontsize=9, fontweight='bold', pad=5)
            ax.grid(True, alpha=0.2, linestyle='--')
            ax.set_xticks(range(0, 24, 6))
            ax.tick_params(labelsize=7)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Feature Importance Analysis")
    
    if SHAP_AVAILABLE:
        try:
            sample_data = forecast_results.iloc[:5].copy()
            feature_cols = ['co', 'no', 'no2', 'o3', 'so2', 'pm2_5', 'pm10', 'nh3', 'year', 'month', 'day', 'hour']
            
            missing_cols = [col for col in feature_cols if col not in sample_data.columns]
            if missing_cols:
                if 'forecast_pollutants_df' in locals() and not forecast_pollutants_df.empty:
                    for col in missing_cols:
                        if col in forecast_pollutants_df.columns:
                            sample_data[col] = forecast_pollutants_df[col].iloc[:len(sample_data)].values
                else:
                    if 'datetime' in sample_data.columns:
                        if 'year' in missing_cols:
                            sample_data['year'] = sample_data['datetime'].dt.year
                        if 'month' in missing_cols:
                            sample_data['month'] = sample_data['datetime'].dt.month
                        if 'day' in missing_cols:
                            sample_data['day'] = sample_data['datetime'].dt.day
                        if 'hour' in missing_cols:
                            sample_data['hour'] = sample_data['datetime'].dt.hour
            
            for col in feature_cols:
                if col not in sample_data.columns:
                    if col in ['year', 'month', 'day', 'hour'] and 'datetime' in sample_data.columns:
                        if col == 'year':
                            sample_data[col] = sample_data['datetime'].dt.year
                        elif col == 'month':
                            sample_data[col] = sample_data['datetime'].dt.month
                        elif col == 'day':
                            sample_data[col] = sample_data['datetime'].dt.day
                        elif col == 'hour':
                            sample_data[col] = sample_data['datetime'].dt.hour
                    else:
                        sample_data[col] = 0
            
            X_sample = sample_data[feature_cols].values
            X_scaled = scaler.transform(X_sample)
            
            # Create SHAP explainer
            with st.spinner("Computing SHAP values..."):
                try:
                    # Try to fix XGBoost model base_score if it's corrupted
                    if hasattr(classifier, 'get_booster'):
                        try:
                            # For XGBoost, try to fix base_score if it's a string
                            booster = classifier.get_booster()
                            config = booster.save_config()
                            import json
                            config_dict = json.loads(config)
                            if 'learner' in config_dict and 'learner_model_param' in config_dict['learner']:
                                base_score = config_dict['learner']['learner_model_param'].get('base_score', '0.5')
                                if isinstance(base_score, str) and '[' in base_score:
                                    # base_score is corrupted (string array), set to default
                                    config_dict['learner']['learner_model_param']['base_score'] = '0.5'
                                    booster.load_config(json.dumps(config_dict))
                        except:
                            pass  # If fix fails, continue with original model
                    
                    # For XGBoost and tree-based models, use TreeExplainer
                    # Use unscaled data for TreeExplainer (it handles scaling internally)
                    explainer = shap.TreeExplainer(classifier)
                    # Use original unscaled features for SHAP (TreeExplainer works better with original scale)
                    shap_values = explainer.shap_values(X_sample[:5])
                except Exception as e:
                    # If TreeExplainer fails due to model issues, use model feature importance
                    error_msg = str(e)
                    if 'could not convert string to float' in error_msg or 'base_score' in error_msg:
                        # Model has corrupted base_score - use feature importance instead
                        raise ValueError("Model configuration issue - using feature importance instead")
                    else:
                        # Other error - try with scaled data
                        try:
                            explainer = shap.TreeExplainer(classifier)
                            shap_values = explainer.shap_values(X_scaled[:5])
                        except:
                            raise ValueError("SHAP computation failed, will use model feature importance")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Feature Importance (Summary)**")
                try:
                    if isinstance(shap_values, list):
                        # Multi-class: SHAP returns list of arrays (one per class)
                        if len(shap_values) > 0:
                            # Check if it's a list of arrays or list of lists
                            if isinstance(shap_values[0], np.ndarray):
                                # List of numpy arrays - average across classes
                                shap_arrays = [np.array(sv, dtype=float) for sv in shap_values]
                                # Take absolute values and average across all classes and samples
                                if shap_arrays[0].ndim == 2:
                                    # Shape: (samples, features) per class
                                    mean_shap = np.mean([np.abs(arr).mean(0) for arr in shap_arrays], axis=0)
                                else:
                                    # Shape: (features,) per class
                                    mean_shap = np.mean([np.abs(arr) for arr in shap_arrays], axis=0)
                            elif isinstance(shap_values[0], (list, tuple)):
                                # List of lists - convert first to array
                                shap_array = np.array(shap_values[0], dtype=float)
                                if shap_array.ndim == 2:
                                    mean_shap = np.abs(shap_array).mean(0)
                                else:
                                    mean_shap = np.abs(shap_array)
                            else:
                                # Single value per class - use first
                                shap_array = np.array(shap_values[0], dtype=float)
                                mean_shap = np.abs(shap_array).mean(0) if shap_array.ndim > 0 else np.abs(shap_array)
                        else:
                            raise ValueError("Empty SHAP values list")
                    elif isinstance(shap_values, np.ndarray):
                        # Already a numpy array
                        if shap_values.ndim == 3:
                            # 3D array: (samples, classes, features) - average across samples and classes
                            mean_shap = np.abs(shap_values).mean(axis=(0, 1))
                        elif shap_values.ndim == 2:
                            # 2D array: (samples, features) - average across samples
                            mean_shap = np.abs(shap_values).mean(0)
                        else:
                            # 1D array
                            mean_shap = np.abs(shap_values)
                    else:
                        # Try to convert to numpy array
                        shap_array = np.array(shap_values, dtype=float)
                        if shap_array.ndim > 1:
                            mean_shap = np.abs(shap_array).mean(0)
                        else:
                            mean_shap = np.abs(shap_array)
                    
                    if mean_shap.ndim > 1:
                        mean_shap = mean_shap.flatten()
                    if len(mean_shap) != len(feature_cols):
                        if len(mean_shap) > len(feature_cols):
                            mean_shap = mean_shap[:len(feature_cols)]
                        else:
                            padded = np.zeros(len(feature_cols))
                            padded[:len(mean_shap)] = mean_shap
                            mean_shap = padded
                except Exception as e:
                    st.warning(f"Error processing SHAP values: {str(e)}")
                    if hasattr(classifier, 'feature_importances_'):
                        mean_shap = classifier.feature_importances_
                    else:
                        raise
                
                feature_importance_df = pd.DataFrame({
                    'Feature': feature_cols,
                    'Importance': mean_shap
                }).sort_values('Importance', ascending=True)
                
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.barh(feature_importance_df['Feature'], feature_importance_df['Importance'], color='#667eea')
                ax.set_xlabel('Mean |SHAP Value|', fontsize=10, fontweight='bold')
                ax.set_title('Feature Importance (SHAP)', fontsize=12, fontweight='bold', pad=10)
                ax.grid(True, alpha=0.2, axis='x', linestyle='--')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            
            with col2:
                st.markdown("**Top Contributing Features**")
                top_features = feature_importance_df.tail(5)
                for idx, row in top_features.iterrows():
                    st.markdown(f"""
                    <div style="background: #f0f0f0; padding: 0.8rem; border-radius: 8px; margin-bottom: 0.5rem;">
                        <div style="display: flex; justify-content: space-between;">
                            <span style="font-weight: bold;">{row['Feature']}</span>
                            <span style="color: #667eea; font-weight: bold;">{row['Importance']:.3f}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
        
        except Exception as e:
            error_msg = str(e)
            if "feature importance" in error_msg.lower() or "Model configuration" in error_msg:
                st.info("ℹ️ Using model feature importance (SHAP unavailable due to model configuration)")
            else:
                st.warning(f"SHAP computation failed: {str(e)}. Using model feature importance instead.")
            if hasattr(classifier, 'feature_importances_'):
                feature_importance = classifier.feature_importances_
                feature_names = feature_cols
                importance_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': feature_importance
                }).sort_values('Importance', ascending=True)
                
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.barh(importance_df['Feature'], importance_df['Importance'], color='#667eea')
                ax.set_xlabel('Importance', fontsize=10, fontweight='bold')
                ax.set_title('Feature Importance (Model)', fontsize=12, fontweight='bold', pad=10)
                ax.grid(True, alpha=0.2, axis='x', linestyle='--')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
    else:
        st.info("SHAP not available. Using model feature importance instead.")
        if hasattr(classifier, 'feature_importances_'):
            feature_importance = classifier.feature_importances_
            feature_names = ['co', 'no', 'no2', 'o3', 'so2', 'pm2_5', 'pm10', 'nh3', 'year', 'month', 'day', 'hour']
            importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': feature_importance
            }).sort_values('Importance', ascending=True)
            
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.barh(importance_df['Feature'], importance_df['Importance'], color='#667eea')
            ax.set_xlabel('Importance', fontsize=10, fontweight='bold')
            ax.set_title('Feature Importance (Model)', fontsize=12, fontweight='bold', pad=10)
            ax.grid(True, alpha=0.2, axis='x', linestyle='--')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

if __name__ == "__main__":
    main()
