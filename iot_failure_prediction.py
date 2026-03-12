import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import classification_report, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# Airline IoT Analytics - Air Pressure System Failure Prediction
# Author: Hemanth Sai Gogineni
# Role: Data Scientist @ SpiceJet Airlines
# ============================================================


def load_iot_sensor_data(filepath: str) -> pd.DataFrame:
    """
    Load IoT sensor readings from AWS RDS and preprocess.
    Sensors: air pressure, temperature, vibration, altitude, speed.
    """
    df = pd.read_csv(filepath, parse_dates=['timestamp'])
    df.sort_values('timestamp', inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"Loaded {len(df)} sensor readings from {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Columns: {list(df.columns)}")
    print(f"Missing values:\n{df.isnull().sum()}")

    # Interpolate missing sensor values (time-series appropriate)
    df.interpolate(method='time', inplace=True)
    df.fillna(method='ffill', inplace=True)
    df.fillna(method='bfill', inplace=True)

    return df


def extract_rolling_features(df: pd.DataFrame, sensor_cols: list,
                              windows: list = [5, 10, 30]) -> pd.DataFrame:
    """
    Extract rolling statistics from time-series sensor data.
    Features: rolling mean, std, min, max, rate of change.
    Critical for detecting gradual degradation in air pressure systems.
    """
    df_feat = df.copy()

    for col in sensor_cols:
        for window in windows:
            df_feat[f'{col}_mean_{window}'] = df[col].rolling(window).mean()
            df_feat[f'{col}_std_{window}'] = df[col].rolling(window).std()
            df_feat[f'{col}_min_{window}'] = df[col].rolling(window).min()
            df_feat[f'{col}_max_{window}'] = df[col].rolling(window).max()

        # Rate of change (derivative)
        df_feat[f'{col}_rate_of_change'] = df[col].diff()
        df_feat[f'{col}_rate_of_change_2'] = df[col].diff().diff()  # acceleration

        # Exponential weighted moving average (sensitive to recent changes)
        df_feat[f'{col}_ewm'] = df[col].ewm(span=10).mean()

    df_feat.dropna(inplace=True)
    print(f"Feature-engineered shape: {df_feat.shape}")
    return df_feat


def detect_anomalies_zscore(df: pd.DataFrame, sensor_cols: list,
                             threshold: float = 3.0) -> pd.DataFrame:
    """
    Z-score based anomaly detection for real-time sensor monitoring.
    Flags readings that deviate >3 standard deviations from rolling mean.
    Used for immediate alerting at SpiceJet's operations center.
    """
    df_anomaly = df.copy()

    for col in sensor_cols:
        rolling_mean = df[col].rolling(window=50).mean()
        rolling_std = df[col].rolling(window=50).std()
        z_scores = np.abs((df[col] - rolling_mean) / (rolling_std + 1e-8))
        df_anomaly[f'{col}_anomaly'] = (z_scores > threshold).astype(int)
        df_anomaly[f'{col}_zscore'] = z_scores

    total_anomalies = df_anomaly[[f'{c}_anomaly' for c in sensor_cols]].any(axis=1).sum()
    print(f"Total anomalous readings detected: {total_anomalies} ({total_anomalies/len(df):.2%})")
    return df_anomaly


def time_series_cross_validation(X: np.ndarray, y: np.ndarray,
                                  n_splits: int = 5) -> dict:
    """
    Time-series aware cross-validation (no data leakage from future).
    Critical for reliable evaluation of predictive maintenance models.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    from sklearn.metrics import roc_auc_score

    models = {
        'Random Forest': RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                                 random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.05,
                                                         random_state=42)
    }

    cv_results = {name: [] for name in models.keys()}

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

        for name, model in models.items():
            model.fit(X_train, y_train)
            y_proba = model.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, y_proba)
            cv_results[name].append(auc)
            print(f"  Fold {fold+1} | {name}: AUC = {auc:.4f}")

    print("\n===== Time-Series CV Results =====")
    for name, scores in cv_results.items():
        print(f"{name}: Mean AUC = {np.mean(scores):.4f} +/- {np.std(scores):.4f}")

    return cv_results


def kibana_dashboard_export(df: pd.DataFrame, sensor_cols: list,
                              output_path: str = 'kibana_data.json'):
    """
    Export processed sensor data in Kibana-compatible JSON format.
    Used to populate real-time dashboards at SpiceJet operations center.
    """
    import json
    records = []
    for _, row in df.iterrows():
        record = {
            '@timestamp': str(row.get('timestamp', '')),
            'flight_id': str(row.get('flight_id', 'UNKNOWN')),
        }
        for col in sensor_cols:
            if col in row:
                record[col] = float(row[col])
        if 'failure_in_24h' in row:
            record['failure_predicted'] = bool(row['failure_in_24h'])
        records.append(record)

    with open(output_path, 'w') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')  # NDJSON format for Kibana/Elasticsearch
    print(f"Exported {len(records)} records to {output_path} (Kibana/Elasticsearch format)")


def plot_sensor_trends(df: pd.DataFrame, sensor_col: str,
                       failure_col: str = 'failure_in_24h'):
    """
    Plot sensor readings with failure events highlighted.
    Visualizes degradation patterns leading up to air pressure failures.
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # Sensor readings
    axes[0].plot(df.index, df[sensor_col], color='steelblue', linewidth=0.8, label=sensor_col)
    if failure_col in df.columns:
        failure_points = df[df[failure_col] == 1]
        axes[0].scatter(failure_points.index, failure_points[sensor_col],
                        color='red', s=20, label='Failure Event', zorder=5)
    axes[0].set_title(f'Air Pressure Sensor: {sensor_col}\n(SpiceJet Airlines IoT Analytics)')
    axes[0].set_ylabel('Sensor Reading')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Rate of change
    if f'{sensor_col}_rate_of_change' in df.columns:
        axes[1].plot(df.index, df[f'{sensor_col}_rate_of_change'],
                     color='orange', linewidth=0.8)
        axes[1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[1].set_title(f'Rate of Change - {sensor_col}')
        axes[1].set_ylabel('dX/dt')
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'sensor_trend_{sensor_col}.png')
    plt.show()


if __name__ == '__main__':
    # Simulate IoT air pressure sensor dataset
    np.random.seed(42)
    n_readings = 20000
    timestamps = pd.date_range(start='2021-07-01', periods=n_readings, freq='1min')

    # Simulate normal operation with occasional degradation
    air_pressure = 1013 + np.random.normal(0, 5, n_readings)  # normal ~1013 hPa
    temperature = 25 + np.random.normal(0, 3, n_readings)
    vibration = np.abs(np.random.normal(0.5, 0.1, n_readings))
    rpm = 3000 + np.random.normal(0, 100, n_readings)

    # Inject 30 failure events with pre-failure degradation pattern
    failure_indices = np.random.choice(range(500, n_readings - 100), size=30, replace=False)
    failure_labels = np.zeros(n_readings)
    for fi in failure_indices:
        # Gradual pressure drop 60 minutes before failure
        for j in range(60):
            if fi - j >= 0:
                air_pressure[fi - j] -= (j * 0.5)  # progressive drop
                vibration[fi - j] += (j * 0.02)  # increasing vibration
        failure_labels[fi] = 1

    df = pd.DataFrame({
        'timestamp': timestamps,
        'air_pressure': air_pressure,
        'temperature': temperature,
        'vibration': vibration,
        'rpm': rpm,
        'flight_id': [f'SG{np.random.randint(100, 999)}' for _ in range(n_readings)],
        'failure_in_24h': failure_labels
    })

    print(f"Dataset: {df.shape}, Failure rate: {df['failure_in_24h'].mean():.3%}")

    # Feature engineering
    sensor_cols = ['air_pressure', 'temperature', 'vibration', 'rpm']
    df_feat = extract_rolling_features(df, sensor_cols)

    # Anomaly detection
    df_feat = detect_anomalies_zscore(df_feat, sensor_cols)

    # Prepare ML features
    exclude_cols = ['timestamp', 'flight_id', 'failure_in_24h']
    feature_cols = [c for c in df_feat.columns if c not in exclude_cols]
    X = df_feat[feature_cols].values
    y = df_feat['failure_in_24h'].values

    # Time-series cross-validation
    print("\nRunning Time-Series Cross-Validation...")
    cv_results = time_series_cross_validation(X, y)

    # Final model training
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, shuffle=False
    )

    final_model = RandomForestClassifier(n_estimators=300, class_weight='balanced',
                                          random_state=42, n_jobs=-1)
    final_model.fit(X_train, y_train)
    y_pred = final_model.predict(X_test)

    print("\n===== Final Model Report =====")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Failure Imminent']))

    # Plot sensor trends
    plot_sensor_trends(df_feat.reset_index(), 'air_pressure', 'failure_in_24h')

    # Export for Kibana dashboard
    kibana_dashboard_export(df_feat.head(1000), sensor_cols)

    print("\nIoT Failure Prediction pipeline complete!")
