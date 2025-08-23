# Models Directory

This directory stores trained machine learning models for the AI auto-scaling system.

## Model Files

### Primary Models
- **`prophet_model.pkl`**: Facebook Prophet time series forecasting model
- **`rf_model.pkl`**: Random Forest regression model for ensemble predictions
- **`primary_model_forecast_2h.csv`**: 2-hour forecast results

### Secondary Models
- **`enhanced_secondary_model.pkl`**: Complete secondary model with:
  - Isolation Forest for anomaly detection
  - LSTM for residual error prediction
  - StandardScaler for feature normalization
  - Model metadata and configuration

## Model Training

Models are trained using the training script:

```bash
python scripts/train_models.py
```

This script will:
1. Load the training datasets
2. Train the primary models (Prophet + Random Forest)
3. Train the secondary model (Isolation Forest + LSTM)
4. Save all models to this directory

## Model Loading

Models are automatically loaded by the API server:

```python
# Primary models
prophet_model = joblib.load('models/prophet_model.pkl')
rf_model = joblib.load('models/rf_model.pkl')

# Secondary model
with open('models/enhanced_secondary_model.pkl', 'rb') as f:
    secondary_model_data = pickle.load(f)
```

## Model Updates

To update models with new data:

1. Add new training data to the `data/` directory
2. Retrain models: `python scripts/train_models.py`
3. Restart the API server to load new models

## Model Performance

Model performance metrics are tracked in:
- Training logs during model creation
- API response times during inference
- Prediction accuracy in production

## Security

- Models are version controlled
- Model files are included in `.gitignore` for large files
- Model integrity is verified during loading
- Backup copies are maintained for rollback scenarios


