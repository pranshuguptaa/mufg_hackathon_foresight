import os
import json
import time
from typing import Optional
from datetime import datetime

import pandas as pd


class PredictiveAutoscaler:
    def __init__(self, initial_instances: int = 4, model_features: Optional[list] = None):
        self.metrics_scaler = None
        self.model_features = model_features or []
        self.initial_instances = initial_instances
        self.current_instances = initial_instances

    @classmethod
    def load_dependencies(cls, filepath: str):
        try:
            import pickle
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            model = cls()
            model.metrics_scaler = model_data['metrics_scaler']
            model.model_features = model_data.get('available_features', [])
            if not model.model_features:
                print("❌ ERROR: The model file does not contain 'available_features'.")
                return None
            print(f"✅ (Part 1) Model dependencies loaded. Features: {model.model_features}")
            return model
        except Exception as e:
            print(f"❌ ERROR loading model file '{filepath}': {e}")
            return None

    def predict_required_instances(self, current_data_row: dict) -> int:
        MAX_INSTANCES = 100
        MIN_INSTANCES = 1
        current_load = current_data_row.get('load-1m', 0)
        predicted_count = 1 + (current_load * 15)
        self.current_instances = int(round(predicted_count))
        self.current_instances = max(MIN_INSTANCES, min(self.current_instances, MAX_INSTANCES))
        return self.current_instances


def run_autoscaler_simulation(models_dir: str, data_file: str, limit: int = 10) -> int:
    print("🚀 (Part 1) Starting Direct Prediction Simulation...")
    print("-" * 70)
    try:
        main_df = pd.read_csv(data_file)
        main_df['timestamp'] = pd.to_datetime(main_df['timestamp'])
    except FileNotFoundError:
        print(f"❌ FATAL: Data file '{data_file}' not found. Cannot run simulation.")
        return 0
    simulation_df = main_df[main_df['timestamp'].dt.second.isin([0, 30])].head(limit)
    model = PredictiveAutoscaler.load_dependencies(os.path.join(models_dir, 'enhanced_secondary_model.pkl'))
    if not model:
        return 0
    previous_instances = model.initial_instances
    action_counter = 0
    for _, row in simulation_df.iterrows():
        required_instances = model.predict_required_instances(row)
        action_data = None
        if required_instances > previous_instances:
            action_data = {"action": "scale-up", "instances": required_instances}
        elif required_instances < previous_instances:
            action_data = {"action": "scale-down", "instances": required_instances}
        if action_data:
            action_counter += 1
            log_filename = f'action_{action_counter}.json'
            with open(log_filename, 'w') as f:
                json.dump(action_data, f, indent=4)
            print(f"📈 ACTION: Saved scaling decision to {log_filename}")
        previous_instances = required_instances
        time.sleep(0.05)
    print("-" * 70)
    print(f"✅ (Part 1) Simulation complete. {action_counter} action files generated.")
    return action_counter
