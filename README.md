# AQI Predictor

End-to-end Air Quality Index prediction system. Predicts AQI for the next 3 days with automated pipelines, feature store integration, and interactive dashboard.

## Quick Start

### Prerequisites
- Python 3.8-3.11
- pip
- Windows OS

### Installation

1. Clone repository:
```bash
git clone <repository-url>
cd air_quality_index_predictor
```

2. Create virtual environment:
```bash
python -m venv venv
venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure environment:
   - Copy `.env.example` to `.env`
   - Add API keys:
     ```
     OPENWEATHER_API_KEY=your_key
     HOPSWORKS_API_KEY=your_key
     HOPSWORKS_PROJECT_NAME=your_project
     USE_HOPSWORKS=true
     LATITUDE=your_latitude
     LONGITUDE=your_longitude
     ```

## Running the App

1. Train models (if needed):
```bash
python src\pipeline\training_pipeline.py
```

2. Run app:
```bash
streamlit run app.py
```

App opens at `http://localhost:8501`

## Running Pipelines

Feature Pipeline:
```bash
python src\pipeline\feature_pipeline.py
```

Training Pipeline:
```bash
python src\pipeline\training_pipeline.py
```

## Project Structure

```
air_quality_index_predictor/
├── src/
│   ├── components/
│   └── pipeline/
├── notebook/
├── app.py
├── config.py
└── requirements.txt
```

## Configuration

All settings in `config.py` and `.env`:
- API keys (OpenWeather, Hopsworks)
- Location coordinates
- Feature store settings

## Features

- Real-time AQI prediction (3-day forecast)
- Feature Store (Hopsworks or CSV)
- Model Registry
- Automated CI/CD
- Interactive dashboard
- AQI alerts
- Feature importance (SHAP)

## Troubleshooting

Models not found:
- Run: `python src\pipeline\training_pipeline.py`

Hopsworks connection failed:
- Check API key in `.env`
- Verify Python version (3.8-3.11)
- System uses CSV fallback automatically

Missing dependencies:
- Reinstall: `pip install -r requirements.txt`
