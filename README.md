# AI-Powered Autoscaling and Security Decision System

A production-ready Python project that implements a two-stage modeling system and an orchestration layer:

- Primary model (Prophet + RandomForest) forecasts expected Active Users for the next 2 hours from yearly data.
- Secondary model (IsolationForest + Tiny LSTM residuals) monitors high-frequency system metrics against the forecast baseline to classify anomalies and trigger scale/security actions.
- FastAPI service exposes forecasting and decision endpoints.
- Generative AI module converts scaling decisions into deployable docker-compose configurations.

## Project Structure

```
.
├── app/                 # FastAPI service
├── data/                # Place CSV datasets here (ignored in git)
├── models/              # Saved models & generated artifacts (ignored in git)
├── scripts/             # CLI entrypoints
├── src/
│   ├── primary_model/
│   ├── secondary_model/
│   ├── genai/
│   └── autoscaler/
├── LICENSE
├── README.md
├── requirements.txt
└── .gitignore
```

## Datasets
- yearly_synthetic_dataset_with_scaling.csv (primary model training)
- system-10_with_features.csv (preferred) or system-10_with_binned_instances.csv (fallback) for secondary model

Place these in `data/`.

## Quickstart

1) Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

2) Train Primary Model

```bash
python scripts/train_primary.py --data data/yearly_synthetic_dataset_with_scaling.csv --out models
```

This saves `models/prophet_model.pkl`, `models/rf_model.pkl`, and `models/primary_model_forecast_2h.csv`.

3) Train Secondary Model

```bash
python scripts/train_secondary.py --data data/system-10_with_features.csv --out models
# or fallback
python scripts/train_secondary.py --data data/system-10_with_binned_instances.csv --out models
```

This saves `models/enhanced_secondary_model.pkl`.

4) Run Autoscaler Simulation + GenAI Config Generation

```bash
python scripts/run_autoscaler_and_genai.py --models models --data data/system-10_with_binned_instances.csv
```

Generates `action_*.json` and `gen_*.yml` in the project root.

5) Start FastAPI

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- Swagger docs: http://localhost:8000/docs
- Health: GET /health
- Primary Forecast: GET /predict/primary?hours=2
- Secondary Decision: POST /predict/secondary
- Realtime Orchestration: POST /predict/realtime

## Notes
- Backend logic is preserved from the notebooks and organized into modules.
- Secondary model works without the primary forecast (uses robust fallback), but using the forecast improves fidelity.
- The GenAI step uses a lightweight real CodeGen model with a safe fallback template and YAML cleansing.

## License
See LICENSE (MIT).
