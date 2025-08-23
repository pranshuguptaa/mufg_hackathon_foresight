import pandas as pd
import numpy as np
import joblib
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import logging
import os
from typing import Optional, Tuple, Dict, Any

logger = logging.getLogger(__name__)

class PrimaryModel:
    """Primary model for time series forecasting"""
    
    def __init__(self):
        self.prophet_model = None
        self.rf_model = None
        self.ensemble_predictions = None
    
    def load_data(self, file_path: str = 'data/yearly_synthetic_dataset_with_scaling.csv') -> Optional[pd.DataFrame]:
        """Load dataset for training"""
        if not os.path.exists(file_path):
            logger.error(f"❌ Error: The file '{file_path}' was not found.")
            return None

        df = pd.read_csv(file_path)
        logger.info(f"✅ Data loaded successfully! Shape: {df.shape}")
        logger.info(f"📌 Columns: {list(df.columns)}")

        # Ensure timestamp conversion
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d-%m-%Y %H:%M', errors='coerce')
        return df
    
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list]:
        """Preprocess data for model training"""
        # Convert to Prophet format
        prophet_df = df.rename(columns={'Timestamp': 'ds', 'Active_Users': 'y'})

        # Define features for Random Forest
        features = [
            'day_of_week', 'hour_of_day', 'hour_sin', 'hour_cos',
            'Lagged_Features', 'is_payday', 'is_month_end', 'is_fiscal_year_end'
        ]
        target = 'Active_Users'

        # Sanity check for features
        missing_features = [f for f in features if f not in df.columns]
        if missing_features:
            logger.warning(f"⚠ Warning: Missing features in dataset: {missing_features}")

        X = df[features]
        y = df[target]

        # Split data (use all data for production model)
        train_size = len(df)
        prophet_train_df = prophet_df.iloc[:train_size]
        rf_X_train, rf_X_test = X.iloc[:train_size], X.iloc[train_size:]
        rf_y_train, rf_y_test = y.iloc[:train_size], y.iloc[train_size:]

        logger.info(f"✅ Data preprocessed. Training on all data.")

        return prophet_train_df, rf_X_train, rf_X_test, rf_y_train, rf_y_test, features
    
    def train_prophet(self, train_df: pd.DataFrame, features: list) -> Prophet:
        """Train Prophet model"""
        m = Prophet(changepoint_prior_scale=0.1, seasonality_prior_scale=10.0)

        # Add custom regressors
        for feature in features:
            if feature in ['is_payday', 'is_month_end', 'is_fiscal_year_end', 'Lagged_Features']:
                m.add_regressor(feature)

        m.fit(train_df)
        logger.info("✅ Prophet model trained.")
        return m
    
    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestRegressor:
        """Train Random Forest model"""
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        logger.info("✅ Random Forest model trained.")
        return rf_model
    
    def make_predictions(self, prophet_model: Prophet, rf_model: RandomForestRegressor, df: pd.DataFrame) -> pd.DataFrame:
        """Make predictions for the next 2 hours"""
        logger.info("Generating a 2-hour prediction based on the current time...")

        # Create a DataFrame with the next 2 hours for forecasting
        forecast_start_time = pd.Timestamp.now().floor('H')
        future_2h = pd.DataFrame({'ds': pd.date_range(start=forecast_start_time, periods=2, freq='H')})

        # Add the required features for the forecast period
        future_2h['day_of_week'] = future_2h['ds'].dt.dayofweek
        future_2h['hour_of_day'] = future_2h['ds'].dt.hour
        future_2h['hour_sin'] = np.sin(2 * np.pi * future_2h['hour_of_day'] / 24)
        future_2h['hour_cos'] = np.cos(2 * np.pi * future_2h['hour_of_day'] / 24)
        future_2h['is_payday'] = future_2h['ds'].dt.day.isin([25, 26]).astype(int)
        future_2h['is_month_end'] = future_2h['ds'].dt.is_month_end.astype(int)
        future_2h['is_fiscal_year_end'] = (
            (future_2h['ds'].dt.month == 3) & 
            (future_2h['ds'].dt.day >= 25)
        ).astype(int)

        # Use the last known value as a proxy for the lagged feature
        future_2h['Lagged_Features'] = df['Active_Users'].iloc[-1]

        # Prophet forecast
        prophet_forecast_2h = prophet_model.predict(future_2h)

        # Random Forest predictions
        rf_predictions_2h = rf_model.predict(future_2h[
            ['day_of_week', 'hour_of_day', 'hour_sin', 'hour_cos',
             'Lagged_Features', 'is_payday', 'is_month_end', 'is_fiscal_year_end']
        ])

        # Ensemble predictions
        prophet_predictions_2h = prophet_forecast_2h['yhat'].values
        ensemble_predictions_2h = (prophet_predictions_2h * 0.5) + (rf_predictions_2h * 0.5)

        # Create final forecast DataFrame
        final_forecast_2h = future_2h.copy()
        final_forecast_2h['predicted_active_users'] = ensemble_predictions_2h

        logger.info("✅ 2-hour forecast generated.")
        return final_forecast_2h
    
    def run(self) -> Optional[pd.DataFrame]:
        """Run the complete training pipeline"""
        logger.info("🚀 Training Primary Model...")

        # Load data
        df = self.load_data()
        if df is None:
            return None

        # Preprocess data
        prophet_train_df, rf_X_train, rf_X_test, rf_y_train, rf_y_test, features = self.preprocess_data(df)

        # Train models
        self.prophet_model = self.train_prophet(prophet_train_df, features)
        self.rf_model = self.train_random_forest(rf_X_train, rf_y_train)

        # Make predictions
        final_forecast = self.make_predictions(self.prophet_model, self.rf_model, df)

        # Save models and forecast
        os.makedirs('models', exist_ok=True)
        joblib.dump(self.prophet_model, 'models/prophet_model.pkl')
        joblib.dump(self.rf_model, 'models/rf_model.pkl')
        final_forecast.to_csv('models/primary_model_forecast_2h.csv', index=False)
        logger.info("✅ Models and 2-hour forecast saved.")

        logger.info("🎉 Primary Model training and forecasting completed successfully!")
        return final_forecast
