from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
import pandas as pd
import numpy as np
import joblib
import pickle
from datetime import datetime
import logging
import os
from typing import Optional


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AppState:
    def __init__(self):
        self.primary_model = None
        self.secondary_model = None
        self.scaling_history = []
        self.active_instances = 4


app_state = AppState()


class SystemMetrics(BaseModel):
    timestamp: str
    load_1m: float
    load_5m: float
    load_15m: float
    cpu_user: float
    cpu_system: float
    cpu_iowait: float
    sys_mem_available: float
    sys_mem_total: float
    disk_io_time: float
    disk_io_read: float
    disk_io_write: float
    requests_per_ip: Optional[float] = None
    source_variety: Optional[float] = None
    source_ip: Optional[str] = None


def load_primary_model() -> bool:
    try:
        prophet_model = joblib.load(os.path.join('models', 'prophet_model.pkl'))
        rf_model = joblib.load(os.path.join('models', 'rf_model.pkl'))
        app_state.primary_model = {
            'prophet': prophet_model,
            'random_forest': rf_model
        }
        logger.info("✅ Primary models loaded successfully")
        return True
    except Exception as e:
        logger.error(f"❌ Error loading primary models: {e}")
        return False


def load_secondary_model() -> bool:
    try:
        with open(os.path.join('models', 'enhanced_secondary_model.pkl'), 'rb') as f:
            model_data = pickle.load(f)

        class APISecondaryModel:
            def __init__(self, model_data):
                self.metrics_scaler = model_data['metrics_scaler']
                self.resid_scaler = model_data['resid_scaler']
                self.iso_forest = model_data['iso_forest']
                self.available_features = model_data['available_features']
                self.sequence_length = model_data.get('sequence_length', 12)
                self.window_resid = []

            def predict(self, input_data, source_ip=None):
                try:
                    input_df = pd.DataFrame([input_data])
                    for feature in self.available_features:
                        if feature not in input_df.columns:
                            input_df[feature] = 0.0
                    input_scaled = self.metrics_scaler.transform(
                        input_df[self.available_features].fillna(method='ffill').fillna(0.0)
                    )
                    iso_score_raw = float(self.iso_forest.decision_function(input_scaled)[0])
                    iso_anom_score = -iso_score_raw
                    action = 'normal'
                    confidence = 0.85
                    reason = "No significant anomaly detected"
                    if iso_anom_score > 0.5:
                        action = 'security_alert'
                        confidence = 0.9
                        reason = "Isolation Forest detected anomaly"
                    elif input_data.get('load_1m', 0) > 0.8:
                        action = 'scale_up'
                        confidence = 0.88
                        reason = "High system load detected"
                    elif input_data.get('load_1m', 0) < 0.2:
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
                except Exception as e:
                    logger.error(f"Prediction error: {e}")
                    return {
                        'action': 'normal',
                        'confidence': 0.5,
                        'reason': f'Prediction error: {e}',
                        'source': 'error',
                        'scores': {}
                    }

        app_state.secondary_model = APISecondaryModel(model_data)
        logger.info("✅ Secondary model loaded successfully")
        return True
    except Exception as e:
        logger.error(f"❌ Error loading secondary model: {e}")
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Starting up Auto-Scaling API")
    primary_loaded = load_primary_model()
    secondary_loaded = load_secondary_model()
    if not primary_loaded or not secondary_loaded:
        logger.warning("⚠️ Some models failed to load. API will run with limited functionality.")
    yield
    logger.info("🛑 Shutting down Auto-Scaling API")


app = FastAPI(
    title="AI-Powered Auto-Scaling API",
    description="API for intelligent scaling decisions based on ML models",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def monitor_scaling_action(action_id: str):
    import asyncio
    await asyncio.sleep(5)
    for action in app_state.scaling_history:
        if action['action_id'] == action_id:
            if np.random.random() > 0.1:
                action['status'] = 'completed'
                logger.info(f"✅ Scaling action {action_id} completed successfully")
            else:
                action['status'] = 'failed'
                logger.warning(f"❌ Scaling action {action_id} failed")
            break


@app.get("/")
async def root():
    return {
        "message": "AI-Powered Auto-Scaling API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "primary_forecast": "/predict/primary",
            "secondary_decision": "/predict/secondary",
            "realtime_decision": "/predict/realtime",
            "scaling_history": "/scaling/history",
            "system_status": "/system/status"
        }
    }


@app.get("/health")
async def health_check():
    models_loaded = {
        "primary_model": app_state.primary_model is not None,
        "secondary_model": app_state.secondary_model is not None
    }
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": models_loaded,
        "active_instances": app_state.active_instances
    }


@app.get("/predict/primary")
async def predict_primary(hours: int = 2):
    if app_state.primary_model is None:
        raise HTTPException(status_code=503, detail="Primary model not loaded")
    try:
        forecast_start_time = pd.Timestamp.now().floor('h')
        future_df = pd.DataFrame({'ds': pd.date_range(start=forecast_start_time, periods=hours, freq='h')})
        future_df['day_of_week'] = future_df['ds'].dt.dayofweek
        future_df['hour_of_day'] = future_df['ds'].dt.hour
        future_df['hour_sin'] = np.sin(2 * np.pi * future_df['hour_of_day'] / 24)
        future_df['hour_cos'] = np.cos(2 * np.pi * future_df['hour_of_day'] / 24)
        future_df['is_payday'] = future_df['ds'].dt.day.isin([25, 26]).astype(int)
        future_df['is_month_end'] = future_df['ds'].dt.is_month_end.astype(int)
        future_df['is_fiscal_year_end'] = ((future_df['ds'].dt.month == 3) & (future_df['ds'].dt.day >= 25)).astype(int)
        future_df['Lagged_Features'] = 1000
        prophet_forecast = app_state.primary_model['prophet'].predict(future_df)
        forecast_data = []
        for _, row in prophet_forecast.iterrows():
            forecast_data.append({
                "timestamp": row['ds'].isoformat(),
                "predicted_active_users": row['yhat'],
                "yhat_lower": row['yhat_lower'],
                "yhat_upper": row['yhat_upper']
            })
        return {
            "forecast_hours": hours,
            "generated_at": datetime.now().isoformat(),
            "forecast": forecast_data
        }
    except Exception as e:
        logger.error(f"Error in primary prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")


@app.post("/predict/secondary")
async def predict_secondary(metrics: SystemMetrics):
    if app_state.secondary_model is None:
        raise HTTPException(status_code=503, detail="Secondary model not loaded")
    try:
        metrics_dict = metrics.dict()
        metrics_dict['load-1m'] = metrics_dict.pop('load_1m')
        metrics_dict['load-5m'] = metrics_dict.pop('load_5m')
        metrics_dict['load-15m'] = metrics_dict.pop('load_15m')
        metrics_dict['cpu-user'] = metrics_dict.pop('cpu_user')
        metrics_dict['cpu-system'] = metrics_dict.pop('cpu_system')
        metrics_dict['cpu-iowait'] = metrics_dict.pop('cpu_iowait')
        metrics_dict['sys-mem-available'] = metrics_dict.pop('sys_mem_available')
        metrics_dict['sys-mem-total'] = metrics_dict.pop('sys_mem_total')
        metrics_dict['disk-io-time'] = metrics_dict.pop('disk_io_time')
        metrics_dict['disk-io-read'] = metrics_dict.pop('disk_io_read')
        metrics_dict['disk-io-write'] = metrics_dict.pop('disk_io_write')
        decision = app_state.secondary_model.predict(metrics_dict, metrics_dict.get('source_ip'))
        if decision['action'] in ['scale_up', 'scale_down']:
            if decision['action'] == 'scale_up':
                decision['target_instances'] = app_state.active_instances + 1
            else:
                decision['target_instances'] = max(1, app_state.active_instances - 1)
            decision['service_name'] = 'web-service'
        decision['timestamp'] = datetime.now().isoformat()
        return decision
    except Exception as e:
        logger.error(f"Error in secondary prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")


@app.post("/predict/realtime")
async def predict_realtime(metrics: SystemMetrics, background_tasks: BackgroundTasks):
    decision = await predict_secondary(metrics)
    if decision['action'] in ['scale_up', 'scale_down']:
        action_id = f"action_{int(datetime.now().timestamp())}_{np.random.randint(1000, 9999)}"
        scaling_action = {
            "action_id": action_id,
            "action_type": decision['action'],
            "service_name": decision.get('service_name', 'web-service'),
            "target_instances": decision.get('target_instances', app_state.active_instances),
            "current_instances": app_state.active_instances,
            "timestamp": datetime.now().isoformat(),
            "status": "pending",
            "rollback_available": True
        }
        app_state.active_instances = scaling_action['target_instances']
        app_state.scaling_history.append(scaling_action)
        background_tasks.add_task(monitor_scaling_action, action_id)
        decision['action_id'] = action_id
    return decision


@app.get("/scaling/history")
async def get_scaling_history(limit: int = 10):
    return {
        "count": len(app_state.scaling_history),
        "history": app_state.scaling_history[-limit:] if app_state.scaling_history else []
    }


@app.get("/system/status")
async def get_system_status():
    return {
        "timestamp": datetime.now().isoformat(),
        "active_instances": app_state.active_instances,
        "models_loaded": {
            "primary": app_state.primary_model is not None,
            "secondary": app_state.secondary_model is not None
        },
        "recent_decisions": app_state.scaling_history[-5:] if app_state.scaling_history else []
    }
