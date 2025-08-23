import pandas as pd
import numpy as np
import joblib
import pickle
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from collections import deque
import logging
from typing import Optional, Dict, Any, List, Tuple
import os

logger = logging.getLogger(__name__)

class SecondaryModel:
    """Secondary model for anomaly detection and security"""
    
    def __init__(self, sequence_length: int = 12):
        self.metrics_scaler = StandardScaler()
        self.resid_scaler = StandardScaler()
        self.iso_forest = None
        self.lstm_model = None
        self.sequence_length = sequence_length
        self.window_resid = deque(maxlen=self.sequence_length)
        self.decision_history = []
        
        # Features for the model
        self.all_features = [
            'load-1m', 'load-5m', 'load-15m',
            'cpu-user', 'cpu-system', 'cpu-iowait',
            'sys-mem-available', 'sys-mem-total',
            'disk-io-time', 'disk-io-read', 'disk-io-write',
            'requests_per_ip', 'source_variety',
            'instances'
        ]
        self.train_df = None
        self.available_features = None
    
    def load_data(self, file_path: str = 'data/system-10_with_binned_instances.csv') -> Optional[pd.DataFrame]:
        """Load secondary dataset"""
        try:
            df = pd.read_csv(file_path)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            logger.info(f"✅ Successfully loaded '{file_path}'")
            return df
        except FileNotFoundError:
            logger.error(f"❌ Error: {file_path} not found")
            return None
        except Exception as e:
            logger.error(f"❌ Error loading data: {e}")
            return None
    
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, list]:
        """Preprocess data for training"""
        self.available_features = [f for f in self.all_features if f in df.columns]
        
        if len(self.available_features) == 0:
            raise ValueError("No expected metric features found in dataset.")

        metrics_mat = df[self.available_features].copy()
        
        # Fill missing values
        for col in ['requests_per_ip', 'source_variety']:
            if col in metrics_mat.columns:
                metrics_mat[col] = metrics_mat[col].fillna(0.0)

        metrics_scaled = self.metrics_scaler.fit_transform(
            metrics_mat.fillna(method='ffill').fillna(0.0)
        )
        
        labels = df['is_ddos_attack'].values if 'is_ddos_attack' in df.columns else None
        
        return df, metrics_scaled, labels
    
    def train_models(self, merged_df: pd.DataFrame, metrics_scaled: np.ndarray):
        """Train Isolation Forest and LSTM models"""
        # Train Isolation Forest
        if 'is_ddos_attack' in merged_df.columns:
            normal_idx = merged_df['is_ddos_attack'] == 0
            X_if = metrics_scaled[normal_idx] if normal_idx.sum() > 10 else metrics_scaled
        else:
            X_if = metrics_scaled

        self.iso_forest = IsolationForest(contamination=0.0007, random_state=42)
        self.iso_forest.fit(X_if)

        # Train LSTM for residual prediction
        resid = merged_df['residual'].values.astype(np.float32)
        resid = pd.Series(resid).fillna(method='ffill').fillna(0.0).values
        resid_scaled = self.resid_scaler.fit_transform(resid.reshape(-1, 1)).flatten()

        X_seq, y_next = [], []
        for i in range(len(resid_scaled) - self.sequence_length):
            X_seq.append(resid_scaled[i:i+self.sequence_length])
            y_next.append(resid_scaled[i+self.sequence_length])
        
        if len(X_seq) > 0:
            X_seq = np.array(X_seq).reshape(-1, self.sequence_length, 1)
            y_next = np.array(y_next).reshape(-1, 1)

            self.lstm_model = Sequential([
                LSTM(16, input_shape=(self.sequence_length, 1)),
                Dropout(0.2),
                Dense(1)
            ])
            self.lstm_model.compile(optimizer='adam', loss='mae')
            self.lstm_model.fit(X_seq, y_next, epochs=10, batch_size=64, verbose=0)

        logger.info("✅ Models trained successfully!")
    
    def predict(self, input_data: Dict[str, Any], source_ip: Optional[str] = None) -> Dict[str, Any]:
        """Make prediction on input data"""
        if not self.available_features:
            raise ValueError("Model not trained yet. Please train the model first.")

        input_df = pd.DataFrame([input_data])
        
        # Ensure all required features are present
        for feature in self.available_features:
            if feature not in input_df.columns:
                if self.train_df is not None and feature in self.train_df.columns:
                    input_df[feature] = self.train_df[feature].mean()
                else:
                    input_df[feature] = 0.0

        input_scaled = self.metrics_scaler.transform(
            input_df[self.available_features].fillna(method='ffill').fillna(0.0)
        )
        
        # Get isolation forest score
        iso_score_raw = float(self.iso_forest.decision_function(input_scaled)[0])
        iso_anom_score = -iso_score_raw

        # Simple decision logic
        action = 'normal'
        confidence = 0.85
        reason = "No significant anomaly detected"

        if iso_anom_score > 0.5:
            action = 'security_alert'
            confidence = 0.9
            reason = "Isolation Forest detected anomaly"
        elif input_data.get('load-1m', 0) > 0.8:
            action = 'scale_up'
            confidence = 0.88
            reason = "High system load detected"
        elif input_data.get('load-1m', 0) < 0.2:
            action = 'scale_down'
            confidence = 0.75
            reason = "Low system load detected"

        return {
            'action': action,
            'confidence': confidence,
            'reason': reason,
            'source': 'isolation_forest',
            'scores': {
                'iso_score_raw': iso_score_raw,
                'iso_anom_score': iso_anom_score
            }
        }
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        model_data = {
            'metrics_scaler': self.metrics_scaler,
            'resid_scaler': self.resid_scaler,
            'iso_forest': self.iso_forest,
            'lstm_model': self.lstm_model,
            'available_features': self.available_features,
            'sequence_length': self.sequence_length,
            'train_df_stats': self.train_df[self.available_features].mean().to_dict() if self.train_df is not None else {}
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        logger.info(f"✅ Model saved to {filepath}")
    
    def run(self) -> Optional['SecondaryModel']:
        """Run the complete training pipeline"""
        logger.info("🔥 Training Enhanced Secondary Model")
        
        # Load data
        df = self.load_data()
        if df is None:
            return None

        # Preprocess data
        merged_df, metrics_scaled, labels = self.preprocess_data(df)
        
        # Train models
        self.train_models(merged_df, metrics_scaled)
        
        # Save model
        self.save_model('models/enhanced_secondary_model.pkl')
        
        logger.info("✅ Secondary Model training completed successfully!")
        return self
