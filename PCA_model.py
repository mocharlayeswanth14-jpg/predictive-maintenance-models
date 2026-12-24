import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from collections import deque
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
DATA_FILE = "file path"
MODEL_ARTIFACT_PATH = 'generator_bearing_pca_v1.joblib'
RESULTS_CSV_PATH = 'predictive_maintenance_pca_results.csv'
DASHBOARD_IMG_PATH = 'bearing_pdm_pca_dashboard.png'

HEALTHY_START = '2012-11-01'
HEALTHY_END = '2012-11-05'
FAILURE_TEMP_LIMIT = 98.0
EWMA_SPAN = 6          # 6 intervals * 10 mins = 1-hour smoothing window
VARIANCE_RETAINED = 0.95  # Retain 95% of healthy physical variance

# Full 18-feature multivariate physics space (includes both Gen1 and Gen2 temps)
FEATURES = [
    'Active Power', 'Reactive power', 'Wind speed', 
    'Rotor speed', 'Generator speed', 'Voltage', 'Current',
    'Generator temperature 1', 'Generator temperature 2', 'Gearbox temperature',
    'Gen1_Temp_Lag1', 'Gen1_Temp_Lag3', 'Gearbox_Temp_Lag1',
    'Gen1_Heating_Rate', 'Sensor_Temp_Spread', 'Gear_Gen_Temp_Diff',
    'Current_Squared', 'Apparent_Power', 'Speed_Ratio'
]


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
# 2. PCA HEALTH INDEX COMPUTATION (SPE / Q-STATISTIC & HOTELLING'S T2)
# ==============================================================================
def compute_pca_metrics(X_scaled: np.ndarray, pca: PCA):
    """
    Computes Hotelling's T^2 (in-model excursion) and SPE / Q-statistic (residual subspace error).
    """
    scores = pca.transform(X_scaled)
    X_reconstructed = pca.inverse_transform(scores)

    # Squared Prediction Error (SPE / Q-statistic): squared Euclidean reconstruction error
    spe_q = np.sum((X_scaled - X_reconstructed) ** 2, axis=1)

    # Hotelling's T^2: sum of squared scores normalized by component eigenvalues
    t2 = np.sum((scores ** 2) / pca.explained_variance_, axis=1)

    return spe_q, t2


def train_and_evaluate(clean_df: pd.DataFrame):
    healthy_mask = (
        (clean_df['UNIX-TS'] >= HEALTHY_START) &
        (clean_df['UNIX-TS'] <= HEALTHY_END) &
        (clean_df['Active Power'] > 50) &
        (clean_df['Generator speed'] > 700)
    )

    train_df = clean_df[healthy_mask].copy()
    X_train_raw = train_df[FEATURES].values

    # Fit StandardScaler & PCA strictly on healthy baseline
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)

    pca = PCA(n_components=VARIANCE_RETAINED, random_state=42)
    pca.fit(X_train_scaled)

    print(f"--- PCA Baseline Model ({HEALTHY_START} to {HEALTHY_END}) ---")
    print(f"Retained Principal Components: {pca.n_components_} (explaining {np.sum(pca.explained_variance_ratio_)*100:.2f}% variance)")

    # Transform entire dataset
    X_all_scaled = scaler.transform(clean_df[FEATURES].values)
    spe_q, t2 = compute_pca_metrics(X_all_scaled, pca)

    clean_df['PCA_SPE_Q'] = spe_q
    clean_df['PCA_Hotelling_T2'] = t2

    # Smooth SPE (Q-statistic) with 1-hour EWMA to suppress wind gust noise
    clean_df['Smoothed_SPE'] = clean_df['PCA_SPE_Q'].ewm(span=EWMA_SPAN).mean()
    clean_df['Smoothed_T2'] = clean_df['PCA_Hotelling_T2'].ewm(span=EWMA_SPAN).mean()

    # Dynamic statistical control limits from healthy baseline (99% & 99.9% / +3σ & +5σ)
    base_spe = clean_df.loc[healthy_mask, 'Smoothed_SPE']
    spe_warn_thresh = base_spe.mean() + (3 * base_spe.std())
    spe_crit_thresh = base_spe.mean() + (5 * base_spe.std())

    base_t2 = clean_df.loc[healthy_mask, 'Smoothed_T2']
    t2_crit_thresh = base_t2.mean() + (5 * base_t2.std())

    print(f"\nSPE Warning Limit (+3σ):  {spe_warn_thresh:.2f}")
    print(f"SPE Critical Limit (+5σ): {spe_crit_thresh:.2f}")
    print(f"Hotelling T2 Critical:    {t2_crit_thresh:.2f}")

    # Classify health state
    def classify_health(row):
        if row['Active Power'] <= 50:
            return 'Idle/Stopped'
        if row['Smoothed_SPE'] > spe_crit_thresh or row['Sensor_Temp_Spread'] > 2.5:
            return 'CRITICAL ALARM'
        if row['Smoothed_SPE'] > spe_warn_thresh or row['Smoothed_T2'] > t2_crit_thresh or row['Sensor_Temp_Spread'] > 1.5:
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

    # Export PCA artifact via joblib
    model_artifact = {
        'scaler': scaler,
        'pca': pca,
        'features': FEATURES,
        'spe_warn_threshold': spe_warn_thresh,
        'spe_crit_threshold': spe_crit_thresh,
        't2_crit_threshold': t2_crit_thresh,
        'failure_temp_limit': FAILURE_TEMP_LIMIT,
        'ewma_alpha': 2 / (EWMA_SPAN + 1)
    }
    joblib.dump(model_artifact, MODEL_ARTIFACT_PATH, compress=3)
    print(f"\nExported PCA model artifact to '{MODEL_ARTIFACT_PATH}'")

    # Save CSV with PermissionError fallback if file is open in Excel
    try:
        clean_df.to_csv(RESULTS_CSV_PATH, index=False)
        print(f"Saved full PCA diagnostic results to '{RESULTS_CSV_PATH}'")
    except PermissionError:
        alt_path = f"predictive_maintenance_pca_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
        clean_df.to_csv(alt_path, index=False)
        print(f"Warning: '{RESULTS_CSV_PATH}' was locked. Saved to '{alt_path}' instead.")

    return clean_df, spe_warn_thresh, spe_crit_thresh, t2_crit_thresh


# ==============================================================================
# 3. DIAGNOSTIC VISUALIZATION DASHBOARD
# ==============================================================================
def plot_dashboard(clean_df: pd.DataFrame, spe_warn: float, spe_crit: float, t2_crit: float):
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 11), sharex=True)

    # Panel 1: Bearing Temperature & Thermal Ceiling
    ax1.plot(clean_df['UNIX-TS'], clean_df['Generator temperature 1'],
             label='Actual Gen Temp 1 (°C)', color='#1f77b4', linewidth=1.2)
    ax1.plot(clean_df['UNIX-TS'], clean_df['Generator temperature 2'],
             label='Actual Gen Temp 2 (°C)', color='#17becf', linestyle='--', linewidth=1.0, alpha=0.8)
    ax1.axhline(FAILURE_TEMP_LIMIT, color='red', linestyle=':', linewidth=1.5,
                label=f'Failure Limit ({FAILURE_TEMP_LIMIT}°C)')
    ax1.set_ylabel('Temperature (°C)', fontweight='bold')
    ax1.set_title('Generator Bearing Multivariate Health Monitoring (Physics-Informed PCA)', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left')

    # Panel 2: Smoothed Squared Prediction Error (SPE / Q-Statistic)
    ax2.plot(clean_df['UNIX-TS'], clean_df['Smoothed_SPE'],
             label='Smoothed SPE (Q-Statistic)', color='#9467bd', linewidth=1.3)
    ax2.axhline(spe_warn, color='orange', linestyle='--', linewidth=1.2,
                label=f'SPE Warning (+3σ: {spe_warn:.2f})')
    ax2.axhline(spe_crit, color='red', linestyle='--', linewidth=1.2,
                label=f'SPE Critical (+5σ: {spe_crit:.2f})')

    crit_mask = clean_df['Health_Status'] == 'CRITICAL ALARM'
    ax2.scatter(clean_df.loc[crit_mask, 'UNIX-TS'], clean_df.loc[crit_mask, 'Smoothed_SPE'],
                color='red', s=18, zorder=5, label='Critical Alarm Triggered')
    ax2.set_ylabel('SPE / Q-Statistic', fontweight='bold')
    ax2.legend(loc='upper left')
    # Panel 3: Smoothed Hotelling's T^2 Statistic
    ax3.plot(clean_df['UNIX-TS'], clean_df['Smoothed_T2'],
             label="Smoothed Hotelling's T²", color='#2ca02c', linewidth=1.2)
    ax3.axhline(t2_crit, color='red', linestyle=':', linewidth=1.2,
                label=f'T² Critical Limit ({t2_crit:.2f})')
    ax3.set_ylabel("Hotelling's T²", fontweight='bold')
    ax3.set_xlabel('Date', fontweight='bold')
    ax3.legend(loc='upper left')
    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax3.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(DASHBOARD_IMG_PATH, dpi=300)
    print(f"Saved PCA diagnostic dashboard plot to '{DASHBOARD_IMG_PATH}'")
    plt.show()

class BearingHealthMonitorPCA:
    def __init__(self, artifact_path: str = MODEL_ARTIFACT_PATH):
        artifact = joblib.load(artifact_path)
        self.scaler = artifact['scaler']
        self.pca = artifact['pca']
        self.features = artifact['features']
        self.spe_warn = artifact['spe_warn_threshold']
        self.spe_crit = artifact['spe_crit_threshold']
        self.t2_crit = artifact['t2_crit_threshold']
        self.fail_limit = artifact['failure_temp_limit']
        self.alpha = artifact['ewma_alpha']
        self.gen1_history = deque(maxlen=13)
        self.gear_history = deque(maxlen=4)
        self.smoothed_spe = None
        self.smoothed_t2 = None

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
        row_df = pd.DataFrame([{
            'Active Power': packet['Active Power'],
            'Reactive power': packet['Reactive power'],
            'Wind speed': packet['Wind speed'],
            'Rotor speed': packet['Rotor speed'],
            'Generator speed': packet['Generator speed'],
            'Voltage': packet['Voltage'],
            'Current': packet['Current'],
            'Generator temperature 1': gen1_temp,
            'Generator temperature 2': gen2_temp,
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
        # Scale & project onto PCA subspace
        X_scaled = self.scaler.transform(row_df.values)
        spe_q, t2 = compute_pca_metrics(X_scaled, self.pca)
        raw_spe, raw_t2 = float(spe_q[0]), float(t2[0])
        if self.smoothed_spe is None:
            self.smoothed_spe = raw_spe
            self.smoothed_t2 = raw_t2
        else:
            self.smoothed_spe = (self.alpha * raw_spe) + ((1 - self.alpha) * self.smoothed_spe)
            self.smoothed_t2 = (self.alpha * raw_t2) + ((1 - self.alpha) * self.smoothed_t2)
        if packet['Active Power'] <= 50:
            status = 'IDLE'
        elif self.smoothed_spe > self.spe_crit or sensor_spread > 2.5:
            status = 'CRITICAL_ALARM'
        elif self.smoothed_spe > self.spe_warn or self.smoothed_t2 > self.t2_crit or sensor_spread > 1.5:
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
            'smoothed_spe': round(self.smoothed_spe, 2),
            'smoothed_t2': round(self.smoothed_t2, 2),
            'sensor_spread': round(sensor_spread, 2),
            'status': status,
            'rul_hours': rul_hours
        }

if __name__ == '__main__':
    # 1. Process historical data & train PCA model
    processed_df = load_and_engineer_features(DATA_FILE)
    results_df, spe_w, spe_c, t2_c = train_and_evaluate(processed_df)
    # 2. Generate 3-panel visual dashboard
    plot_dashboard(results_df, spe_w, spe_c, t2_c)
    # 3. Test real-time SCADA inference using the exported joblib artifact
    print("\n--- Testing Real-Time SCADA Stream Inference (PCA) ---")
    monitor = BearingHealthMonitorPCA(MODEL_ARTIFACT_PATH)
    raw_stream = pd.read_csv(DATA_FILE)
    # Stream rows around the Nov 6-7 thermal spike to demonstrate live alerting
    sample_stream = raw_stream.iloc[840:860]
    for _, row in sample_stream.iterrows():
        alert_payload = monitor.process_scada_packet(row.to_dict())
        print(alert_payload)