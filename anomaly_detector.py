"""
anomaly_detector_with_animation.py

- Loads (or trains) an IsolationForest anomaly detector + scaler
- Applies it to new flight telemetry CSV (latitude, longitude, altitude, imu_acc_x, imu_gyro_x)
- Saves results CSV + static plots
- Produces a flight replay animation (mp4 preferred, gif fallback)
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import animation
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from datetime import datetime

# -------------------------
# Configuration (edit paths)
# -------------------------
MODEL_PATH = 'models/uav_anomaly_detector.pkl'
SCALER_PATH = 'models/uav_feature_scaler.pkl'
TRAIN_DATA = 'data/test_engineered_features_labels.csv'   # used to train if no model present
INPUT_CSV = 'data/new_flight_data.csv'               # file to analyze
OUTPUT_CSV = 'data/new_flight_with_anomalies.csv'
OUT_3D_PLOT = 'data/3d_anomalies_plot.png'
OUT_TIMESERIES = 'data/time_series_anomalies.png'
ANIM_MP4 = f"data/flight_replay_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
ANIM_GIF = f"data/flight_replay_{datetime.now().strftime('%Y%m%d_%H%M%S')}.gif"

FEATURE_COLS = ['latitude', 'longitude', 'altitude', 'imu_acc_x', 'imu_gyro_x']

os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

# -------------------------
# Helper: train a model if missing
# -------------------------
def train_and_save_model(train_csv=TRAIN_DATA, model_path=MODEL_PATH, scaler_path=SCALER_PATH):
    if not os.path.exists(train_csv):
        raise FileNotFoundError(f"Training CSV not found at {train_csv}. Provide a file to train or pre-save a model.")
    print("Training IsolationForest model from", train_csv)
    df_train = pd.read_csv(train_csv)
    if not all(c in df_train.columns for c in FEATURE_COLS):
        raise ValueError(f"Training CSV must contain columns: {FEATURE_COLS}")
    X = df_train[FEATURE_COLS].fillna(df_train[FEATURE_COLS].mean())
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    model = IsolationForest(n_estimators=200, contamination=0.02, random_state=42)
    model.fit(Xs)
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"Saved model -> {model_path}")
    print(f"Saved scaler -> {scaler_path}")
    return model, scaler

# -------------------------
# Load model & scaler (or train)
# -------------------------
if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("Loaded model and scaler from models/")
else:
    model, scaler = train_and_save_model()

# -------------------------
# Load new flight CSV
# -------------------------
if not os.path.exists(INPUT_CSV):
    print(f"Input CSV not found at {INPUT_CSV}. Create or copy your telemetry CSV there and re-run.")
    sys.exit(1)

df = pd.read_csv(INPUT_CSV)
missing = [c for c in FEATURE_COLS if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns in input CSV: {missing}")

# ensure timestamp present or create index time
if 'timestamp' in df.columns:
    try:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    except Exception:
        # leave it as string if parse fails
        pass
else:
    df['timestamp'] = pd.RangeIndex(start=0, stop=len(df), step=1)

# -------------------------
# Prepare features & predict anomalies
# -------------------------
X_new = df[FEATURE_COLS].fillna(df[FEATURE_COLS].mean())
Xs_new = scaler.transform(X_new)
pred = model.predict(Xs_new)   # 1 -> normal, -1 -> anomaly
df['anomaly'] = np.where(pred == -1, 1, 0)

# Save CSV with labels
df.to_csv(OUTPUT_CSV, index=False)
print(f"Saved labelled CSV -> {OUTPUT_CSV}")
print(f"Detected {df['anomaly'].sum()} anomalies out of {len(df)} samples")

# -------------------------
# Static visualizations (3D + timeseries)
# -------------------------
sns.set(style='whitegrid')
# 3D scatter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
colors = np.where(df['anomaly']==1, 'red', 'green')
ax.scatter(df['longitude'], df['latitude'], df['altitude'], c=colors, s=20, alpha=0.7)
ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude'); ax.set_zlabel('Altitude (m)')
ax.set_title('3D Flight Path (red = anomaly)')
plt.tight_layout()
plt.savefig(OUT_3D_PLOT, dpi=200)
plt.close(fig)
print(f"Saved 3D plot -> {OUT_3D_PLOT}")

# timeseries plots: altitude, imu_acc_x, imu_gyro_x
fig2, axs = plt.subplots(3,1, figsize=(12,9), sharex=True)
if 'timestamp' in df.columns:
    xcol = 'timestamp'
else:
    xcol = None

axs[0].plot(df[xcol] if xcol else df.index, df['altitude'], color='grey')
axs[0].scatter(df[xcol] if xcol else df.index, df['altitude'], c=df['anomaly'].map({0:'green',1:'red'}), s=10)
axs[0].set_title('Altitude')

axs[1].plot(df[xcol] if xcol else df.index, df['imu_acc_x'], color='grey')
axs[1].scatter(df[xcol] if xcol else df.index, df['imu_acc_x'], c=df['anomaly'].map({0:'green',1:'red'}), s=10)
axs[1].set_title('IMU Acc X')

axs[2].plot(df[xcol] if xcol else df.index, df['imu_gyro_x'], color='grey')
axs[2].scatter(df[xcol] if xcol else df.index, df['imu_gyro_x'], c=df['anomaly'].map({0:'green',1:'red'}), s=10)
axs[2].set_title('IMU Gyro X')

plt.tight_layout()
plt.savefig(OUT_TIMESERIES, dpi=200)
plt.close(fig2)
print(f"Saved time-series plot -> {OUT_TIMESERIES}")

# -------------------------
# Animation: moving marker along GPS path
# -------------------------
# Prepare animation data
lons = df['longitude'].values
lats = df['latitude'].values
alts = df['altitude'].values
anoms = df['anomaly'].values
n = len(df)

# Create figure for animation (2D map + text)
figA, axA = plt.subplots(figsize=(8, 6))
axA.set_aspect('equal', adjustable='box')
axA.plot(lons, lats, color='lightgray', linewidth=1, zorder=1)  # full path in background
scat_norm = axA.scatter([], [], c='green', s=40, zorder=3)
scat_anom = axA.scatter([], [], c='red', s=60, zorder=4)
marker, = axA.plot([], [], marker='o', color='blue', markersize=8, zorder=5)
title_text = axA.text(0.02, 0.95, '', transform=axA.transAxes)

axA.set_xlabel('Longitude'); axA.set_ylabel('Latitude')
axA.set_title('Flight Replay (anomalies in red)')

# Set axis limits with small padding
pad = 0.001
axA.set_xlim(min(lons)-pad, max(lons)+pad)
axA.set_ylim(min(lats)-pad, max(lats)+pad)

# Animation update function
def init():
    scat_norm.set_offsets(np.empty((0,2)))
    scat_anom.set_offsets(np.empty((0,2)))
    marker.set_data([], [])
    title_text.set_text('')
    return scat_norm, scat_anom, marker, title_text

def update(i):
    # trail up to current i
    trail_lons = lons[:i+1]
    trail_lats = lats[:i+1]

    # update marker (current position)
    marker.set_data([trail_lons[-1]], [trail_lats[-1]])

    # normal points up to i
    normal_idx = np.where(anoms[:i+1] == 0)[0]
    anom_idx = np.where(anoms[:i+1] == 1)[0]

    if len(normal_idx) > 0:
        scat_norm.set_offsets(np.column_stack((lons[normal_idx], lats[normal_idx])))
    else:
        scat_norm.set_offsets(np.empty((0,2)))

    if len(anom_idx) > 0:
        scat_anom.set_offsets(np.column_stack((lons[anom_idx], lats[anom_idx])))
    else:
        scat_anom.set_offsets(np.empty((0,2)))

    # title text with time and anomaly count so far
    ts = df['timestamp'].iloc[i] if 'timestamp' in df.columns else f"idx {i}"
    title_text.set_text(f"{ts}   anomalies so far: {anoms[:i+1].sum()}")
    return scat_norm, scat_anom, marker, title_text


# -------------------------
# Adaptive-speed Animation
# -------------------------
print("\n🎥 Displaying live animation window...")

# Automatically set animation speed based on flight length
target_duration_sec = 20  # desired total playback time
n_frames = len(df)
fps = max(10, min(60, int(n_frames / target_duration_sec)))  # clamp between 10–60 FPS
interval_ms = int(1000 / fps)

print(f"📏 Flight samples: {n_frames}")
print(f"⚙️ Adaptive animation speed: {fps} FPS  (~{target_duration_sec} sec total)\n")

# --- Create figure and axes ---
figA = plt.figure(figsize=(10, 6))
gs = figA.add_gridspec(1, 5, width_ratios=[4, 0.3, 0.1, 0.1, 0.1])  # main plot + bar + spacing
axA = figA.add_subplot(gs[0, 0])  # main 2D flight plot
axBar = figA.add_subplot(gs[0, 1])  # vertical altitude bar

# --- Flight map setup ---
axA.set_aspect('equal', adjustable='box')
axA.plot(lons, lats, color='lightgray', linewidth=1, zorder=1)
scat_norm = axA.scatter([], [], c='green', s=30, zorder=3, label="Normal")
scat_anom = axA.scatter([], [], c='red', s=60, zorder=4, label="Anomaly")
marker, = axA.plot([], [], marker='o', color='blue', markersize=8, zorder=5)
title_text = axA.text(0.02, 0.95, '', transform=axA.transAxes, fontsize=10)

axA.set_xlabel('Longitude')
axA.set_ylabel('Latitude')
axA.set_title('Drone Flight Replay with Altitude Monitor')

pad = 0.001
axA.set_xlim(min(lons)-pad, max(lons)+pad)
axA.set_ylim(min(lats)-pad, max(lats)+pad)

# --- Altitude progress bar setup ---
alt_min, alt_max = float(df['altitude'].min()), float(df['altitude'].max())
bar_height = alt_max - alt_min
bar_fill = axBar.barh(
    [0], [0], height=0.8, color='skyblue'
)
axBar.set_xlim(0, bar_height)
axBar.set_ylim(-1, 1)
axBar.set_xticks([])
axBar.set_yticks([])
axBar.set_title('Altitude', fontsize=9, pad=10, rotation=270)
axBar.invert_xaxis()  # flip bar direction for aesthetics

# --- Update function ---
def init():
    scat_norm.set_offsets(np.empty((0, 2)))
    scat_anom.set_offsets(np.empty((0, 2)))
    marker.set_data([], [])
    bar_fill[0].set_width(0)
    title_text.set_text('')
    return scat_norm, scat_anom, marker, bar_fill[0], title_text

def update(i):
    trail_lons = lons[:i+1]
    trail_lats = lats[:i+1]

    # Update current marker position
    marker.set_data([trail_lons[-1]], [trail_lats[-1]])

    # Separate normal vs anomaly points
    normal_idx = np.where(anoms[:i+1] == 0)[0]
    anom_idx = np.where(anoms[:i+1] == 1)[0]

    if len(normal_idx) > 0:
        scat_norm.set_offsets(np.column_stack((lons[normal_idx], lats[normal_idx])))
    else:
        scat_norm.set_offsets(np.empty((0, 2)))

    if len(anom_idx) > 0:
        scat_anom.set_offsets(np.column_stack((lons[anom_idx], lats[anom_idx])))
    else:
        scat_anom.set_offsets(np.empty((0, 2)))

    # --- Altitude bar update ---
    current_alt = float(alts[i])
    normalized = (current_alt - alt_min) / bar_height * bar_height
    bar_fill[0].set_width(normalized)

    # --- Title update ---
    ts = df['timestamp'].iloc[i] if 'timestamp' in df.columns else f"Frame {i}"
    title_text.set_text(
        f"{ts} | Alt: {current_alt:.1f} m | Anomalies so far: {anoms[:i+1].sum()}"
    )

    return scat_norm, scat_anom, marker, bar_fill[0], title_text

# --- Create animation ---
anim = animation.FuncAnimation(
    figA,
    update,
    frames=n_frames,
    init_func=init,
    blit=False,
    interval=interval_ms,
    repeat=False
)

# --- Display animation interactively ---
plt.tight_layout()
plt.show()
print("✅ Animation finished.")



