# Data Directory

This directory contains datasets used for training and testing the AI auto-scaling system.

## Files

- `yearly_synthetic_dataset_with_scaling.csv` - Primary dataset for time series forecasting
- `system-10_with_binned_instances.csv` - Secondary dataset for anomaly detection

## Data Sources

The datasets contain synthetic system metrics including:
- Load averages (1m, 5m, 15m)
- CPU usage (user, system, iowait)
- Memory metrics
- Disk I/O statistics
- Network metrics
- Timestamp information

## Usage

These datasets are automatically used by the training scripts:
- `scripts/train_models.py` - Uses both datasets for model training
- Primary model uses the yearly dataset for forecasting
- Secondary model uses the system dataset for anomaly detection

## Data Privacy

All data is synthetic and does not contain any real system information.


