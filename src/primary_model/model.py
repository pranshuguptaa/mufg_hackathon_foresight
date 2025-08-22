import os
import logging
import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from typing import Optional, List, Tuple


logging.getLogger('prophet').setLevel(logging.WARNING)
logging.getLogger('cmdstanpy').setLevel(logging.WARNING)


class PrimaryModel:
    """Primary model combining Prophet and RandomForest for 2-hour forecast."""

    def __init__(self):
        self.prophet_model = None
        self.rf_model = None

    def load_data(self, file_path: str) -> Optional[pd.DataFrame]:
        if not os.path.exists(file_path):
            print(f"❌ Error: The file '{file_path}' was not found.")
            return None
        df = pd.read_csv(file_path)
        print(f"✅ Data loaded successfully! Shape: {df.shape}")
        print(f"📌 Columns: {list(df.columns)}")
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d-%m-%Y %H:%M', errors='coerce')
        return df

    def preprocess_data(self, df: pd.DataFrame):
        prophet_df = df.rename(columns={'Timestamp': 'ds', 'Active_Users': 'y'})
        features = [
            'day_of_week', 'hour_of_day', 'hour_sin', 'hour_cos',
            'Lagged_Features', 'is_payday', 'is_month_end', 'is_fiscal_year_end'
        ]
        target = 'Active_Users'
        missing_features = [f for f in features if f not in df.columns]
        if missing_features:
            print(f"⚠ Warning: Missing features in dataset: {missing_features}")
        X = df[features]
        y = df[target]
        train_size = len(df)
        prophet_train_df = prophet_df.iloc[:train_size]
        rf_X_train, rf_X_test = X.iloc[:train_size], X.iloc[train_size:]
        rf_y_train, rf_y_test = y.iloc[:train_size], y.iloc[train_size:]
        print("✅ Data preprocessed. Training on all data.")
        return prophet_train_df, rf_X_train, rf_X_test, rf_y_train, rf_y_test, features

    def train_prophet(self, train_df: pd.DataFrame, features: List[str]) -> Prophet:
        m = Prophet(changepoint_prior_scale=0.1, seasonality_prior_scale=10.0)
        for feature in features:
            if feature in ['is_payday', 'is_month_end', 'is_fiscal_year_end', 'Lagged_Features']:
                m.add_regressor(feature)
        m.fit(train_df)
        print("✅ Prophet model trained.")
        return m

    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestRegressor:
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        print("✅ Random Forest model trained.")
        return rf_model

    def make_predictions(self, prophet_model: Prophet, rf_model: RandomForestRegressor, df: pd.DataFrame) -> pd.DataFrame:
        print("Generating a 2-hour prediction based on the current time...")
        forecast_start_time = pd.Timestamp.now().floor('h')
        future_2h = pd.DataFrame({'ds': pd.date_range(start=forecast_start_time, periods=2, freq='h')})
        future_2h['day_of_week'] = future_2h['ds'].dt.dayofweek
        future_2h['hour_of_day'] = future_2h['ds'].dt.hour
        future_2h['hour_sin'] = np.sin(2 * np.pi * future_2h['hour_of_day'] / 24)
        future_2h['hour_cos'] = np.cos(2 * np.pi * future_2h['hour_of_day'] / 24)
        future_2h['is_payday'] = future_2h['ds'].dt.day.isin([25, 26]).astype(int)
        future_2h['is_month_end'] = future_2h['ds'].dt.is_month_end.astype(int)
        future_2h['is_fiscal_year_end'] = ((future_2h['ds'].dt.month == 3) & (future_2h['ds'].dt.day >= 25)).astype(int)
        future_2h['Lagged_Features'] = df['Active_Users'].iloc[-1]
        prophet_forecast_2h = prophet_model.predict(future_2h)
        rf_predictions_2h = rf_model.predict(future_2h[
            ['day_of_week', 'hour_of_day', 'hour_sin', 'hour_cos',
             'Lagged_Features', 'is_payday', 'is_month_end', 'is_fiscal_year_end']
        ])
        prophet_predictions_2h = prophet_forecast_2h['yhat'].values
        ensemble_predictions_2h = (prophet_predictions_2h * 0.5) + (rf_predictions_2h * 0.5)
        final_forecast_2h = future_2h.copy()
        final_forecast_2h['predicted_active_users'] = ensemble_predictions_2h
        print("✅ 2-hour forecast generated.")
        return final_forecast_2h

    def run(self, data_path: str, artifacts_dir: str) -> pd.DataFrame:
        os.makedirs(artifacts_dir, exist_ok=True)
        print("🚀 Training Primary Model...")
        df = self.load_data(data_path)
        if df is None:
            raise FileNotFoundError(data_path)
        prophet_train_df, rf_X_train, _, rf_y_train, _, features = self.preprocess_data(df)
        self.prophet_model = self.train_prophet(prophet_train_df, features)
        self.rf_model = self.train_random_forest(rf_X_train, rf_y_train)
        final_forecast = self.make_predictions(self.prophet_model, self.rf_model, df)
        joblib.dump(self.prophet_model, os.path.join(artifacts_dir, 'prophet_model.pkl'))
        joblib.dump(self.rf_model, os.path.join(artifacts_dir, 'rf_model.pkl'))
        forecast_csv = os.path.join(artifacts_dir, 'primary_model_forecast_2h.csv')
        final_forecast.to_csv(forecast_csv, index=False)
        print("✅ Models and 2-hour forecast saved.")
        print("🎉 Primary Model training and forecasting completed successfully!")
        return final_forecast
