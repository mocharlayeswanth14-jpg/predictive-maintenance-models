# SCADA-Based Generator Thermal Monitoring Models

This repository contains three independent model implementations for SCADA-based generator thermal monitoring and anomaly detection:

- `RFR_model.py` — Random Forest Regression (RFR)
- `SVM_model.py` — Support Vector Regression (SVR), using a StandardScaler + SVR pipeline
- `PCA_model.py` — Principal Component Analysis (PCA), using SPE/Q-statistic and Hotelling's T²

## Setup

Install the required packages:

```bash
pip install numpy pandas matplotlib scikit-learn joblib
```

## Dataset

Place the SCADA CSV dataset in `data/` (or specify a different location). The scripts expect a CSV with the column names used in the source dataset, including `UNIX-TS`, generator temperatures, power, wind speed, rotor/generator speed, voltage, current, and gearbox temperature.

## Run

```bash
python RFR_model.py --data data/scada_offshore_wind_turbine_poland.csv
python SVM_model.py --data data/scada_offshore_wind_turbine_poland.csv
python PCA_model.py --data data/scada_offshore_wind_turbine_poland.csv
```

Alternatively, set the `SCADA_DATA_FILE` environment variable and run a script without `--data`.

## Outputs

Each script writes its model artifact (`.joblib`), diagnostic results (`.csv`), and dashboard plot (`.png`) to the current working directory. Output names are configured near the top of each script.

## Research note

The scripts retain the original modelling workflow and thresholds. Estimated RUL values are trend-based estimates and should not be interpreted as validated remaining useful life without suitable failure-time ground truth and validation.
