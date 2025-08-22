import argparse
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from src.secondary_model.model import EnhancedSecondaryModel


def main():
    parser = argparse.ArgumentParser(description="Train Enhanced Secondary Model (IF + TinyLSTM)")
    parser.add_argument('--data', required=True, help='Path to system-10_with_features.csv or system-10_with_binned_instances.csv')
    parser.add_argument('--out', default='models', help='Directory to save model artifact')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = pd.read_csv(args.data)
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])

    model = EnhancedSecondaryModel(sequence_length=12)

    merged_df = model.compute_primary_residuals(df, prophet_forecast_df=None, rf_model=None)
    if 'is_ddos_attack' not in merged_df.columns:
        raise ValueError("'is_ddos_attack' column not found for splitting.")

    feature_columns = [f for f in model.all_features if f in merged_df.columns] + ['residual']
    X = merged_df[feature_columns].copy()
    y = merged_df['is_ddos_attack']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_df = X_train.copy()
    train_df['is_ddos_attack'] = y_train

    model.train_df = train_df.copy()
    metrics_scaled_train, _, _ = model.load_and_prepare_data(train_df)
    model.train_models(train_df, metrics_scaled_train)

    model_path = os.path.join(args.out, 'enhanced_secondary_model.pkl')
    model.save_model(model_path)
    print("✅ Secondary Model training and saving completed.")


if __name__ == "__main__":
    main()
