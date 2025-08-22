import os
import time
import json
import pickle
import hashlib
from collections import deque
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


class ThreatIntelligenceAPI:
    def __init__(self):
        self.malicious_ips = {
            '192.168.1.100': {'threat_level': 'high', 'attack_type': 'ddos'},
            '10.0.0.50': {'threat_level': 'medium', 'attack_type': 'brute_force'},
            '172.16.0.25': {'threat_level': 'low', 'attack_type': 'scanning'},
            '185.220.101.132': {'threat_level': 'high', 'attack_type': 'botnet'},
            '45.129.56.200': {'threat_level': 'medium', 'attack_type': 'scanner'}
        }
        self.malicious_domains = {
            'malicious-domain.com': {'threat_level': 'high', 'attack_type': 'phishing'}
        }
        self.last_update = datetime.now()

    def check_ip_reputation(self, ip_address: Optional[str]):
        return self.malicious_ips.get(ip_address, None) if ip_address else None

    def check_domain_reputation(self, domain: Optional[str]):
        return self.malicious_domains.get(domain, None) if domain else None

    def update_threat_feed(self) -> bool:
        if datetime.now() - self.last_update > timedelta(hours=1):
            self.last_update = datetime.now()
            return True
        return False


class PredictiveMaintenanceEngine:
    def __init__(self):
        self.maintenance_threshold = 0.15
        self.health_history = deque(maxlen=100)
        self.network_metrics_history = deque(maxlen=100)
        self.maintenance_alerts = []

    def analyze_system_health(self, metrics: Dict[str, float]):
        health_indicators = {
            'disk_io_degradation': self._check_disk_health(metrics),
            'memory_leak_detection': self._check_memory_patterns(metrics),
            'cpu_thermal_stress': self._check_cpu_patterns(metrics),
            'network_degradation': self._check_network_health(metrics),
            'network_health': self._check_network_advanced(metrics)
        }
        overall_health = np.mean(list(health_indicators.values()))
        self.health_history.append(overall_health)
        if len(self.health_history) >= 20:
            recent_avg = np.mean(list(self.health_history)[-10:])
            older_avg = np.mean(list(self.health_history)[-20:-10])
            if recent_avg < older_avg - self.maintenance_threshold:
                alert = {
                    'timestamp': datetime.now(),
                    'type': 'predictive_maintenance',
                    'severity': 'warning',
                    'details': health_indicators,
                    'recommendation': self._generate_maintenance_recommendation(health_indicators)
                }
                self.maintenance_alerts.append(alert)
                return alert
        return None

    def _check_disk_health(self, metrics: Dict[str, float]) -> float:
        disk_io_time = metrics.get('disk-io-time', 0)
        return max(0, 1 - (disk_io_time / 100))

    def _check_memory_patterns(self, metrics: Dict[str, float]) -> float:
        available_mem = metrics.get('sys-mem-available', 0)
        total_mem = metrics.get('sys-mem-total', max(available_mem, 1))
        mem_usage_ratio = 1 - (available_mem / total_mem)
        return max(0, 1 - mem_usage_ratio)

    def _check_cpu_patterns(self, metrics: Dict[str, float]) -> float:
        cpu_user = metrics.get('cpu-user', 0)
        load_1m = metrics.get('load-1m', 0)
        return max(0, 1 - ((cpu_user + load_1m) / 200))

    def _check_network_health(self, metrics: Dict[str, float]) -> float:
        load_1m = metrics.get('load-1m', 0)
        return max(0, 1 - (load_1m / 10))

    def _check_network_advanced(self, metrics: Dict[str, float]) -> float:
        load_1m = metrics.get('load-1m', 0)
        disk_io = metrics.get('disk-io-time', 0)
        network_health = max(0, 1 - (load_1m / 15 + disk_io / 200))
        self.network_metrics_history.append(network_health)
        return network_health

    def _generate_maintenance_recommendation(self, indicators: Dict[str, float]):
        recommendations = []
        if indicators['disk_io_degradation'] < 0.5:
            recommendations.append("Check disk health and consider replacement")
        if indicators['memory_leak_detection'] < 0.5:
            recommendations.append("Investigate memory leaks and restart services")
        if indicators['cpu_thermal_stress'] < 0.5:
            recommendations.append("Check CPU cooling and thermal management")
        if indicators['network_degradation'] < 0.5:
            recommendations.append("Analyze network performance and connectivity")
        if indicators['network_health'] < 0.5:
            recommendations.append("Check network connectivity and bandwidth")
        return recommendations


class AutomatedRollbackSystem:
    def __init__(self):
        self.rollback_scripts = {}
        self.deployment_history = []
        self.health_check_timeout = 300

    def create_rollback_plan(self, action_id: str, current_state: Dict[str, Any], proposed_action: Dict[str, Any]) -> Dict[str, Any]:
        rollback_script = {
            'action_id': action_id,
            'timestamp': datetime.now(),
            'rollback_commands': self._generate_rollback_commands(current_state, proposed_action),
            'health_checks': self._define_health_checks(proposed_action),
            'timeout': self.health_check_timeout
        }
        self.rollback_scripts[action_id] = rollback_script
        return rollback_script

    def _generate_rollback_commands(self, current_state: Dict[str, Any], proposed_action: Dict[str, Any]):
        commands = []
        if proposed_action['type'] == 'scale_up':
            commands.extend([
                f"docker-compose down {proposed_action.get('service_name', 'web')}",
                f"docker-compose scale {proposed_action.get('service_name', 'web')}={current_state.get('instances', 1)}",
                "docker system prune -f"
            ])
        elif proposed_action['type'] == 'scale_down':
            commands.extend([
                f"docker-compose scale {proposed_action.get('service_name', 'web')}={current_state.get('instances', 3)}",
                "docker-compose up -d"
            ])
        return commands

    def _define_health_checks(self, proposed_action: Dict[str, Any]):
        return [
            "curl -f http://localhost:8000/health || exit 1",
            "docker ps | grep healthy || exit 1",
            f"[ $(docker ps | grep {proposed_action.get('service_name', 'web')} | wc -l) -eq {proposed_action.get('target_instances', 1)} ]"
        ]

    def monitor_deployment_health(self, action_id: str) -> bool:
        if action_id not in self.rollback_scripts:
            return False
        health_status = self._perform_health_checks(self.rollback_scripts[action_id]['health_checks'])
        if not health_status:
            self._execute_rollback(action_id)
            return False
        return True

    def _perform_health_checks(self, health_checks):
        import random
        return random.random() > 0.1

    def _execute_rollback(self, action_id: str):
        rollback_plan = self.rollback_scripts[action_id]
        for command in rollback_plan['rollback_commands']:
            print(f"  > {command}")
        self.deployment_history.append({
            'action_id': action_id,
            'result': 'rolled_back',
            'timestamp': datetime.now()
        })


class EnhancedSecondaryModel:
    def __init__(self, sequence_length: int = 12):
        self.metrics_scaler = StandardScaler()
        self.resid_scaler = StandardScaler()
        self.iso_forest = None
        self.lstm_model = None
        self.threat_intel = ThreatIntelligenceAPI()
        self.predictive_maintenance = PredictiveMaintenanceEngine()
        self.rollback_system = AutomatedRollbackSystem()
        self.sequence_length = sequence_length
        self.window_resid = deque(maxlen=self.sequence_length)
        self.decision_history = []
        self.all_features = [
            'load-1m','load-5m','load-15m',
            'cpu-user','cpu-system','cpu-iowait',
            'sys-mem-available','sys-mem-total',
            'disk-io-time','disk-io-read','disk-io-write',
            'requests_per_ip','source_variety',
            'instances'
        ]
        self.train_df = None
        self.available_features = None

    def save_model(self, filepath: str):
        model_data = {
            'metrics_scaler': self.metrics_scaler,
            'resid_scaler': self.resid_scaler,
            'iso_forest': self.iso_forest,
            'lstm_model': self.lstm_model,
            'available_features': self.available_features,
            'sequence_length': self.sequence_length,
            'train_df_stats': self.train_df[self.available_features].mean().to_dict() if self.train_df is not None else {}
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"✅ Model saved to {filepath}")

    @classmethod
    def load_model(cls, filepath: str):
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        model = cls(sequence_length=model_data.get('sequence_length', 12))
        model.metrics_scaler = model_data['metrics_scaler']
        model.resid_scaler = model_data['resid_scaler']
        model.iso_forest = model_data['iso_forest']
        model.lstm_model = model_data['lstm_model']
        model.available_features = model_data['available_features']
        model.train_df = pd.DataFrame([model_data['train_df_stats']]) if model_data.get('train_df_stats') else None
        print(f"✅ Model loaded from {filepath}")
        return model

    def compute_primary_residuals(self, secondary_df: pd.DataFrame, prophet_forecast_df: Optional[pd.DataFrame] = None, rf_model=None) -> pd.DataFrame:
        df = secondary_df.copy()
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values('timestamp')
        if 'load-1m' not in df.columns:
            raise ValueError("secondary_df must contain 'load-1m' for residual calculation.")
        df['actual'] = df['load-1m']
        prophet_pred = None
        if prophet_forecast_df is not None:
            pf = prophet_forecast_df.copy()
            if 'ds' in pf.columns:
                pf.rename(columns={'ds': 'timestamp'}, inplace=True)
            if 'yhat' not in pf.columns:
                yhat_col = [c for c in pf.columns if c.lower().startswith('forecast')]
                if yhat_col:
                    pf['yhat'] = pf[yhat_col[0]]
            if 'timestamp' in pf.columns and 'yhat' in pf.columns:
                pf['timestamp'] = pd.to_datetime(pf['timestamp'])
                prophet_pred = pf[['timestamp', 'yhat']]
        df = df.merge(prophet_pred, on='timestamp', how='left') if prophet_pred is not None else df
        df['yhat'] = df['yhat'].interpolate().bfill().ffill() if 'yhat' in df.columns else np.nan
        df['rf_hat'] = np.nan
        def ensemble_row(r):
            if not np.isnan(r.get('yhat', np.nan)) and not np.isnan(r.get('rf_hat', np.nan)):
                return 0.5 * r['yhat'] + 0.5 * r['rf_hat']
            elif not np.isnan(r.get('yhat', np.nan)):
                return r['yhat']
            elif not np.isnan(r.get('rf_hat', np.nan)):
                return r['rf_hat']
            else:
                return np.nan
        df['ensemble_forecast'] = df.apply(ensemble_row, axis=1)
        if df['ensemble_forecast'].isna().any():
            df['ensemble_forecast'] = df['ensemble_forecast'].fillna(df['actual'].rolling(30, min_periods=1).mean())
        df['residual'] = df['actual'] - df['ensemble_forecast']
        return df

    def load_and_prepare_data(self, secondary_df: pd.DataFrame):
        self.available_features = [f for f in self.all_features if f in secondary_df.columns]
        if len(self.available_features) == 0:
            raise ValueError("No expected metric features found in secondary_df.")
        metrics_mat = secondary_df[self.available_features].copy()
        for col in ['requests_per_ip', 'source_variety']:
            if col in metrics_mat.columns:
                metrics_mat[col] = metrics_mat[col].fillna(0.0)
        metrics_scaled = self.metrics_scaler.fit_transform(metrics_mat.fillna(method='ffill').fillna(0.0))
        metrics_scaled_df = pd.DataFrame(metrics_scaled, columns=self.available_features, index=secondary_df.index)
        labels = secondary_df['is_ddos_attack'].values if 'is_ddos_attack' in secondary_df.columns else None
        return metrics_scaled, metrics_scaled_df, labels

    def train_models(self, merged_df: pd.DataFrame, metrics_scaled: np.ndarray):
        if 'is_ddos_attack' in merged_df.columns:
            normal_idx = merged_df['is_ddos_attack'] == 0
            X_if = metrics_scaled[normal_idx] if normal_idx.sum() > 10 else metrics_scaled
        else:
            X_if = metrics_scaled
        self.iso_forest = IsolationForest(contamination=0.0007, random_state=42)
        self.iso_forest.fit(X_if)
        resid = merged_df['residual'].values.astype(np.float32)
        resid = pd.Series(resid).fillna(method='ffill').fillna(0.0).values
        resid_scaled = self.resid_scaler.fit_transform(resid.reshape(-1, 1)).flatten()
        X_seq, y_next = [], []
        for i in range(len(resid_scaled) - self.sequence_length):
            X_seq.append(resid_scaled[i:i + self.sequence_length])
            y_next.append(resid_scaled[i + self.sequence_length])
        X_seq = np.array(X_seq).reshape(-1, self.sequence_length, 1)
        y_next = np.array(y_next).reshape(-1, 1)
        self.lstm_model = Sequential([
            LSTM(16, input_shape=(self.sequence_length, 1)),
            Dropout(0.2),
            Dense(1)
        ])
        self.lstm_model.compile(optimizer='adam', loss='mae')
        self.lstm_model.fit(X_seq, y_next, epochs=10, batch_size=64, verbose=0)
        print("✅ Models trained successfully!")

    def _predict_lstm_residual_error(self, new_residual: float) -> float:
        if new_residual is None or np.isnan(new_residual):
            return 0.0
        resid_scaled = float(self.resid_scaler.transform(np.array([[new_residual]])).flatten()[0])
        self.window_resid.append(resid_scaled)
        if len(self.window_resid) < self.sequence_length:
            return 0.0
        x = np.array(self.window_resid).reshape(1, self.sequence_length, 1)
        y_hat_next = float(self.lstm_model.predict(x, verbose=0).flatten()[0])
        lstm_error = abs(y_hat_next - resid_scaled)
        return float(lstm_error)

    def _iso_forest_score(self, current_metrics_row_scaled: np.ndarray) -> Tuple[float, float]:
        iso_score_raw = float(self.iso_forest.decision_function([current_metrics_row_scaled])[0])
        iso_anom_score = -iso_score_raw
        return iso_score_raw, iso_anom_score

    def enhanced_threat_detection(self, decision_context: Dict[str, Any]) -> Dict[str, Any]:
        current_row = decision_context['current_row']
        current_row_scaled = decision_context['current_row_scaled']
        source_ip = decision_context.get('source_ip')
        forecast = decision_context.get('ensemble_forecast', np.nan)
        residual = decision_context.get('residual', 0.0)
        iso_score_raw, iso_anom_score = self._iso_forest_score(current_row_scaled)
        lstm_error = self._predict_lstm_residual_error(residual)
        threat_intel_result = self.threat_intel.check_ip_reputation(source_ip) if source_ip else None
        rpi = current_row.get('requests_per_ip', np.nan)
        src_var = current_row.get('source_variety', np.nan)
        iso_threshold_raw = -0.05
        lstm_threshold = 0.75
        legit_spike = (current_row.get('load-1m', 0.0) > forecast * 1.10 if not np.isnan(forecast) else False) and (iso_score_raw > iso_threshold_raw)
        descriptor_attack = False
        if not np.isnan(rpi) and not np.isnan(src_var):
            descriptor_attack = (rpi > 1000) and (src_var < 3)
        reason_parts = []
        action = 'normal'
        confidence = 0.85
        if threat_intel_result and threat_intel_result['threat_level'] in ['high', 'medium']:
            action = 'security_alert'
            confidence = 0.97
            reason_parts.append(f"Threat intel: {threat_intel_result['attack_type']}")
        elif (iso_score_raw < iso_threshold_raw and lstm_error > lstm_threshold) or descriptor_attack:
            action = 'security_alert'
            confidence = 0.9
            triggers = []
            if iso_score_raw < iso_threshold_raw:
                triggers.append("IsolationForest")
            if lstm_error > lstm_threshold:
                triggers.append("TinyLSTM residuals")
            if descriptor_attack:
                triggers.append("security descriptors")
            reason_parts.append(" & ".join(triggers) + " flagged anomaly")
        elif legit_spike:
            action = 'scale_up'
            confidence = 0.88
            reason_parts.append("Legitimate traffic spike vs forecast")
        else:
            action = 'normal'
            confidence = 0.9
            reason_parts.append("No significant anomaly")
        decision = {
            'action': action,
            'confidence': round(confidence, 3),
            'reason': "; ".join(reason_parts),
            'source': 'ensemble_fusion',
            'scores': {
                'iso_score_raw': round(float(iso_score_raw), 4),
                'iso_anom_score': round(float(iso_anom_score), 4),
                'lstm_error': round(float(lstm_error), 4),
                'descriptor_attack': bool(descriptor_attack)
            }
        }
        return decision

    def execute_scaling_action(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        if decision['action'] == 'scale_up':
            action_id = hashlib.md5(f"{datetime.now()}{decision}".encode()).hexdigest()[:8]
            current_state = {'instances': 2, 'service': 'web'}
            proposed_action = {
                'type': 'scale_up',
                'target_instances': 4,
                'service_name': 'web'
            }
            rollback_plan = self.rollback_system.create_rollback_plan(action_id, current_state, proposed_action)
            print(f"🚀 Executing scaling action {action_id}")
            print(f"📋 Rollback plan has {len(rollback_plan['rollback_commands'])} commands")
            time.sleep(1)
            deployment_success = self.rollback_system.monitor_deployment_health(action_id)
            return {'action_id': action_id, 'success': deployment_success, 'rollback_available': True}
        return {'action_id': None, 'success': True, 'rollback_available': False}

    def predict_on_input(self, input_data: Dict[str, Any], source_ip: Optional[str] = None) -> Dict[str, Any]:
        if not self.available_features:
            raise ValueError("Model not trained yet. Please train the model first.")
        input_df = pd.DataFrame([input_data])
        for feature in self.available_features:
            if feature not in input_df.columns:
                if self.train_df is not None and feature in self.train_df.columns:
                    input_df[feature] = self.train_df[feature].mean()
                else:
                    input_df[feature] = 0.0
        input_scaled = self.metrics_scaler.transform(input_df[self.available_features].fillna(method='ffill').fillna(0.0))
        ensemble_forecast = input_data.get('load-1m', 1.0) * 0.9
        residual = input_data.get('load-1m', 1.0) - ensemble_forecast
        decision = self.enhanced_threat_detection({
            'current_row': input_data,
            'current_row_scaled': input_scaled[0],
            'source_ip': source_ip,
            'ensemble_forecast': ensemble_forecast,
            'residual': residual
        })
        return decision
