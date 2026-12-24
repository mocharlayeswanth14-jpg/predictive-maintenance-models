import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from collections import deque
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
DATA_FILE = "file path"
MODEL_ARTIFACT_PATH = 'generator_bearing_svm_v1.joblib'
RESULTS_CSV_PATH = 'predictive_maintenance_svm_results.csv'
DASHBOARD_IMG_PATH = 'bearing_pdm_svm_dashboard.png'

HEALTHY_START = '2012-11-01'
HEALTHY_END = '2012-11-05'
FAILURE_TEMP_LIMIT = 98.0
EWMA_SPAN = 6  # 6 intervals * 10 mins = 1-hour smoothing window

FEATURES = [
    'Active Power', 'Reactive power', 'Wind speed', 
    'Rotor speed', 'Generator speed', 'Voltage', 'Current',
    'Gearbox temperature', 'Gen1_Temp_Lag1', 'Gen1_Temp_Lag3',
    'Gearbox_Temp_Lag1', 'Gen1_Heating_Rate', 'Sensor_Temp_Spread',
    'Gear_Gen_Temp_Diff', 'Current_Squared', 'Apparent_Power', 'Speed_Ratio'
]
TARGET = 'Generator temperature 1'


# ==============================================================================
# 1. DATA PREPARATION & PHYSICS FEATURE ENGINEERING
# ==============================================================================
def load_and_engineer_features(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df['UNIX-TS'] = pd.to_datetime(df['UNIX-TS'], format='%d-%m-%Y %H:%M')
    df = df.sort_values('UNIX-TS').reset_index(drop=True)

    # Filter out sensor dropouts / negative temperature glitches
    clean_df = df[
        (df['Generator temperature 1'] > 0) & 
        (df['Generator temperature 2'] > 0) & 
        (df['Voltage'] > 0)
    ].copy()

    # Thermal inertia (10-min and 30-min lags)
    clean_df['Gen1_Temp_Lag1'] = clean_df['Generator temperature 1'].shift(1)
    clean_df['Gen1_Temp_Lag3'] = clean_df['Generator temperature 1'].shift(3)
    clean_df['Gearbox_Temp_Lag1'] = clean_df['Gearbox temperature'].shift(1)

    # Heating rate (dT/dt over 30 mins)
    clean_df['Gen1_Heating_Rate'] = (clean_df['Generator temperature 1'] - clean_df['Gen1_Temp_Lag3']) / 3.0

    # Thermal spreads (sensor divergence & drivetrain differential)
    clean_df['Sensor_Temp_Spread'] = np.abs(clean_df['Generator temperature 1'] - clean_df['Generator temperature 2'])
    clean_df['Gear_Gen_Temp_Diff'] = clean_df['Gearbox temperature'] - clean_df['Generator temperature 1']

    # Electrical losses (Joule heating proxy I^2) & apparent power
    clean_df['Current_Squared'] = clean_df['Current'] ** 2
    clean_df['Apparent_Power'] = np.sqrt(clean_df['Active Power']**2 + clean_df['Reactive power']**2)

    # Mechanical slip / coupling ratio
    clean_df['Speed_Ratio'] = np.where(
        clean_df['Generator speed'] > 0,
        clean_df['Rotor speed'] / clean_df['Generator speed'],
        0.0
    )

    return clean_df.dropna().reset_index(drop=True)


# ==============================================================================
# 2. SVM MODEL TRAINING, RESIDUAL ANALYSIS & RUL ESTIMATION
# ==============================================================================
def train_and_evaluate(clean_df: pd.DataFrame):
    healthy_mask = (
        (clean_df['UNIX-TS'] >= HEALTHY_START) &
        (clean_df['UNIX-TS'] <= HEALTHY_END) &
        (clean_df['Active Power'] > 50) &
        (clean_df['Generator speed'] > 700)
    )

    train_df = clean_df[healthy_mask].copy()
    X_train, y_train = train_df[FEATURES], train_df[TARGET]

    # Build Pipeline: StandardScaler is mandatory for SVM/SVR kernel distance calculations
    svm_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(
            kernel='rbf',
            C=10.0,         # Regularization parameter for smooth thermodynamic curve fitting
            epsilon=0.1,    # Insensitive tube (±0.1°C sensor noise tolerance)
            gamma='scale'
        ))
    ])
    svm_pipeline.fit(X_train, y_train)

    train_preds = svm_pipeline.predict(X_train)
    print(f"--- SVM Baseline Model Performance ({HEALTHY_START} to {HEALTHY_END}) ---")
    print(f"MAE: {mean_absolute_error(y_train, train_preds):.3f} °C")
    print(f"R2:  {r2_score(y_train, train_preds):.4f}")

    # Predict across full dataset & compute EWMA smoothed residuals
    clean_df['Predicted_Gen1_Temp'] = svm_pipeline.predict(clean_df[FEATURES])
    clean_df['Residual'] = clean_df['Generator temperature 1'] - clean_df['Predicted_Gen1_Temp']
    clean_df['Smoothed_Residual'] = clean_df['Residual'].ewm(span=EWMA_SPAN).mean()

    # Dynamic statistical thresholds from healthy baseline
    baseline_res = clean_df.loc[healthy_mask, 'Smoothed_Residual']
    warning_threshold = baseline_res.mean() + (3 * baseline_res.std())
    critical_threshold = baseline_res.mean() + (5 * baseline_res.std())

    print(f"\nWarning Threshold (+3σ):  {warning_threshold:.2f} °C")
    print(f"Critical Threshold (+5σ): {critical_threshold:.2f} °C")

    # Classify health state
    def classify_health(row):
        if row['Active Power'] <= 50:
            return 'Idle/Stopped'
        if row['Smoothed_Residual'] > critical_threshold or row['Sensor_Temp_Spread'] > 2.5:
            return 'CRITICAL ALARM'
        if row['Smoothed_Residual'] > warning_threshold or row['Sensor_Temp_Spread'] > 1.5:
            return 'WARNING'
        return 'Normal'

    clean_df['Health_Status'] = clean_df.apply(classify_health, axis=1)

    # Estimate RUL (hours) using rolling 2-hour (12-step) temperature trend
    clean_df['Temp_Trend_Per_Hr'] = clean_df['Generator temperature 1'].diff(12) / 2.0

    def estimate_rul(row):
        if row['Health_Status'] in ['WARNING', 'CRITICAL ALARM'] and row['Temp_Trend_Per_Hr'] > 0.1:
            margin = max(0.0, FAILURE_TEMP_LIMIT - row['Generator temperature 1'])
            return round(margin / row['Temp_Trend_Per_Hr'], 1)
        return np.nan

    clean_df['Estimated_RUL_Hours'] = clean_df.apply(estimate_rul, axis=1)

    # Export scaled SVM pipeline artifact via joblib
    model_artifact = {
        'model': svm_pipeline,
        'features': FEATURES,
        'warning_threshold': warning_threshold,
        'critical_threshold': critical_threshold,
        'failure_temp_limit': FAILURE_TEMP_LIMIT,
        'ewma_alpha': 2 / (EWMA_SPAN + 1)
    }
    joblib.dump(model_artifact, MODEL_ARTIFACT_PATH, compress=3)
    print(f"\nExported SVM model artifact to '{MODEL_ARTIFACT_PATH}'")

    # Save CSV with PermissionError fallback if file is open in Excel
    try:
        clean_df.to_csv(RESULTS_CSV_PATH, index=False)
        print(f"Saved full diagnostic results to '{RESULTS_CSV_PATH}'")
    except PermissionError:
        alt_path = f"predictive_maintenance_svm_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
        clean_df.to_csv(alt_path, index=False)
        print(f"Warning: '{RESULTS_CSV_PATH}' was locked. Saved to '{alt_path}' instead.")

    return clean_df, warning_threshold, critical_threshold


# ==============================================================================
# 3. DIAGNOSTIC VISUALIZATION DASHBOARD
# ==============================================================================
def plot_dashboard(clean_df: pd.DataFrame, warn_thresh: float, crit_thresh: float):
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 11), sharex=True)

    # Panel 1: Actual vs. Healthy Baseline Temperature
    ax1.plot(clean_df['UNIX-TS'], clean_df['Generator temperature 1'],
             label='Actual Gen Temp 1 (°C)', color='#1f77b4', linewidth=1.2)
    ax1.plot(clean_df['UNIX-TS'], clean_df['Predicted_Gen1_Temp'],
             label='SVM Healthy Baseline Prediction (°C)', color='#2ca02c', linestyle='--', linewidth=1.2, alpha=0.85)
    ax1.axhline(FAILURE_TEMP_LIMIT, color='red', linestyle=':', linewidth=1.5,
                label=f'Failure Limit ({FAILURE_TEMP_LIMIT}°C)')
    ax1.set_ylabel('Temperature (°C)', fontweight='bold')
    ax1.set_title('Generator Bearing Health Monitoring & Predictive Maintenance (SVM Model)', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left')

    # Panel 2: Smoothed Thermal Residuals & Thresholds
    ax2.plot(clean_df['UNIX-TS'], clean_df['Smoothed_Residual'],
             label='Smoothed Residual (Actual - SVM Predicted)', color='#9467bd', linewidth=1.3)
    ax2.axhline(warn_thresh, color='orange', linestyle='--', linewidth=1.2,
                label=f'Warning (+3σ: {warn_thresh:.2f}°C)')
    ax2.axhline(crit_thresh, color='red', linestyle='--', linewidth=1.2,
                label=f'Critical (+5σ: {crit_thresh:.2f}°C)')

    crit_mask = clean_df['Health_Status'] == 'CRITICAL ALARM'
    ax2.scatter(clean_df.loc[crit_mask, 'UNIX-TS'], clean_df.loc[crit_mask, 'Smoothed_Residual'],
                color='red', s=18, zorder=5, label='Critical Alarm Triggered')
    ax2.set_ylabel('Residual Error (°C)', fontweight='bold')
    ax2.legend(loc='upper left')

    # Panel 3: Sensor Divergence
    ax3.plot(clean_df['UNIX-TS'], clean_df['Sensor_Temp_Spread'],
             label='|Gen Temp 1 - Gen Temp 2| Spread (°C)', color='#d62728', linewidth=1.1)
    ax3.axhline(1.5, color='orange', linestyle=':', linewidth=1.2, label='Warning Spread (1.5°C)')
    ax3.axhline(2.5, color='red', linestyle=':', linewidth=1.2, label='Critical Spread (2.5°C)')
    ax3.set_ylabel('Temp Spread (°C)', fontweight='bold')
    ax3.set_xlabel('Date', fontweight='bold')
    ax3.legend(loc='upper left')

    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax3.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.savefig(DASHBOARD_IMG_PATH, dpi=300)
    print(f"Saved SVM diagnostic dashboard plot to '{DASHBOARD_IMG_PATH}'")
    plt.show()

class BearingHealthMonitorSVM:
    def __init__(self, artifact_path: str = MODEL_ARTIFACT_PATH):
        artifact = joblib.load(artifact_path)
        self.model = artifact['model']  # Includes fitted StandardScaler + SVR
        self.features = artifact['features']
        self.warn_thresh = artifact['warning_threshold']
        self.crit_thresh = artifact['critical_threshold']
        self.fail_limit = artifact['failure_temp_limit']
        self.alpha = artifact['ewma_alpha']
        self.gen1_history = deque(maxlen=13)
        self.gear_history = deque(maxlen=4)
        self.smoothed_residual = None

    def process_scada_packet(self, packet: dict) -> dict:
        gen1_temp = packet['Generator temperature 1']
        gen2_temp = packet['Generator temperature 2']
        gear_temp = packet['Gearbox temperature']

        # Immediate sensor fault check
        if gen1_temp <= 0 or gen2_temp <= 0 or packet['Voltage'] <= 0:
            return {'timestamp': packet.get('UNIX-TS'), 'status': 'SENSOR_FAULT', 'rul_hours': None}

        self.gen1_history.append(gen1_temp)
        self.gear_history.append(gear_temp)
        if len(self.gen1_history) < 4:
            return {'timestamp': packet.get('UNIX-TS'), 'status': 'INITIALIZING_BUFFER', 'rul_hours': None}

        # Compute physics features on the fly
        gen1_lag1 = self.gen1_history[-2]
        gen1_lag3 = self.gen1_history[-4]
        gear_lag1 = self.gear_history[-2]
        heating_rate = (gen1_temp - gen1_lag3) / 3.0
        sensor_spread = abs(gen1_temp - gen2_temp)
        gear_gen_diff = gear_temp - gen1_temp
        current_sq = packet['Current'] ** 2
        apparent_power = np.sqrt(packet['Active Power']**2 + packet['Reactive power']**2)
        speed_ratio = (packet['Rotor speed'] / packet['Generator speed']) if packet['Generator speed'] > 0 else 0.0
        row_data = pd.DataFrame([{
            'Active Power': packet['Active Power'],
            'Reactive power': packet['Reactive power'],
            'Wind speed': packet['Wind speed'],
            'Rotor speed': packet['Rotor speed'],
            'Generator speed': packet['Generator speed'],
            'Voltage': packet['Voltage'],
            'Current': packet['Current'],
            'Gearbox temperature': gear_temp,
            'Gen1_Temp_Lag1': gen1_lag1,
            'Gen1_Temp_Lag3': gen1_lag3,
            'Gearbox_Temp_Lag1': gear_lag1,
            'Gen1_Heating_Rate': heating_rate,
            'Sensor_Temp_Spread': sensor_spread,
            'Gear_Gen_Temp_Diff': gear_gen_diff,
            'Current_Squared': current_sq,
            'Apparent_Power': apparent_power,
            'Speed_Ratio': speed_ratio
        }])[self.features]

        # Pipeline automatically scales features before SVR prediction
        pred_temp = float(self.model.predict(row_data)[0])
        raw_residual = gen1_temp - pred_temp
        if self.smoothed_residual is None:
            self.smoothed_residual = raw_residual
        else:
            self.smoothed_residual = (self.alpha * raw_residual) + ((1 - self.alpha) * self.smoothed_residual)

        if packet['Active Power'] <= 50:
            status = 'IDLE'
        elif self.smoothed_residual > self.crit_thresh or sensor_spread > 2.5:
            status = 'CRITICAL_ALARM'
        elif self.smoothed_residual > self.warn_thresh or sensor_spread > 1.5:
            status = 'WARNING'
        else:
            status = 'NORMAL'

        rul_hours = None
        if status in ['WARNING', 'CRITICAL_ALARM'] and len(self.gen1_history) == 13:
            trend_per_hr = (gen1_temp - self.gen1_history[0]) / 2.0
            if trend_per_hr > 0.1:
                margin = max(0.0, self.fail_limit - gen1_temp)
                rul_hours = round(margin / trend_per_hr, 1)

        return {
            'timestamp': packet.get('UNIX-TS'),
            'actual_temp': round(gen1_temp, 2),
            'predicted_temp': round(pred_temp, 2),
            'smoothed_residual': round(self.smoothed_residual, 2),
            'sensor_spread': round(sensor_spread, 2),
            'status': status,
            'rul_hours': rul_hours
        }


if __name__ == '__main__':
    # 1. Process historical data & train SVM model
    processed_df = load_and_engineer_features(DATA_FILE)
    results_df, warn_th, crit_th = train_and_evaluate(processed_df)
    # 2. Generate 3-panel visual dashboard
    plot_dashboard(results_df, warn_th, crit_th)
    # 3. Test real-time SCADA inference using the exported joblib artifact
    print("\n--- Testing Real-Time SCADA Stream Inference (SVM) ---")
    monitor = BearingHealthMonitorSVM(MODEL_ARTIFACT_PATH)
    raw_stream = pd.read_csv(DATA_FILE)
    # Stream rows around the Nov 6-7 thermal spike to demonstrate live alerting
    sample_stream = raw_stream.iloc[840:860]
    for _, row in sample_stream.iterrows():
        alert_payload = monitor.process_scada_packet(row.to_dict())
        print(alert_payload)