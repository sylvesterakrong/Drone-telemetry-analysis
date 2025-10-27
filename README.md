# 🛰️ UAV Telemetry Anomaly Detection & Flight Visualization

A Python-based project for analyzing and visualizing drone telemetry data (GPS, IMU, wind, battery, etc.), detecting anomalies using machine learning, and replaying flight paths interactively in 3D. The data set used was from Kaggle ([UAV Autonomous Navigation Dataset](https://www.kaggle.com/datasets/ziya07/uav-autonomous-navigation-dataset?utm_source=chatgpt.com)).

---

## 🚀 Overview

This project demonstrates how to:

- Load and clean **UAV flight telemetry data**
- Engineer features for anomaly detection
- Train an **Isolation Forest** model to detect GPS and IMU anomalies
- Visualize telemetry data in **3D flight paths** and **correlation heatmaps**
- Replay drone flights interactively using **Matplotlib animation**
- Generate a **live altitude bar** during replay

The system can be adapted for real drone data (e.g., PX4, ArduPilot, or custom telemetry logs) and is ideal for research or prototyping drone monitoring systems.

More information can be found here [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/sylvesterakrong/Drone-telemetry-analysis)

---

## 🧠 Features

- 🛰️ **Data Preprocessing:** Reads real UAV telemetry (GPS, IMU, wind, battery)
- 🤖 **Machine Learning:** Isolation Forest anomaly detection
- 📈 **Correlation Analysis:** Detect relationships between flight metrics
- 🎥 **3D Flight Animation:** Interactive drone path replay with live altitude bar
- 🔎 **Flight Anomalies:** Highlights sensor or GPS inconsistencies
- 💾 **Model Persistence:** Saves trained model and scaler for reuse

---

## 🧩 How It Works

### **Step 1 — Training the Anomaly Detector**

When you first run:

```bash
python anomaly_detector.py
```

If no model or scaler exists, the script automatically trains a new **Isolation Forest** model using:

```
data/engineered_features_labels.csv
```

and saves:

```
models/uav_anomaly_detector.pkl
models/uav_feature_scaler.pkl
```

---

### **Step 2 — Analyzing New Flight Data**

Place your flight data at:

```
data/new_flight_data.csv
```

with columns like:

```
timestamp, latitude, longitude, altitude, imu_acc_x, imu_gyro_x, wind_speed, battery_level, ...
```

Then rerun:

```bash
python anomaly_detector.py
```

You’ll get:

- **`data/new_flight_with_anomalies.csv`** → labeled results  
- **3D and time-series plots** → `data/3d_anomalies_plot.png`, `data/time_series_anomalies.png`  
- **Live animation replay** (with altitude bar)

---

### **Step 3 — Interactive Flight Replay**

When the script reaches:

```
🎥 Displaying live animation window...
```

A window opens showing:

- Blue marker → current drone position  
- Green trail → normal points  
- Red blips → anomalies  
- Right-side bar → live altitude level  

You can pause, close, or replay as needed.

---

## 🧮 Correlation and Summary Analysis

Run this section in a notebook or Python script to inspect relationships between flight parameters:

```python
import seaborn as sns
import matplotlib.pyplot as plt

numeric_cols = ['altitude', 'speed', 'wind_speed', 'battery_level',
                'imu_acc_x', 'imu_gyro_x', 'lidar_distance']

corr = df[numeric_cols].corr()

plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0)
plt.title("Correlation Matrix of UAV Flight Telemetry")
plt.tight_layout()
plt.show()

df.groupby('obstacle_detected').agg({
    'altitude': ['mean', 'max'],
    'speed': ['mean', 'max'],
    'battery_level': 'mean'
}).round(2)
```

---

## 📊 Visualization Examples

### 🛰️ 3D Flight Path

![3D Plot Example](data/3d_anomalies_plot.png)

### 📈 Time-Series Trends

![Time-Series Example](data/time_series_anomalies.png)

---

## 🧠 Technical Concepts

| Concept | Description |
|----------|--------------|
| **Isolation Forest** | Unsupervised ML algorithm that isolates outlier data points (anomalies). |
| **StandardScaler** | Normalizes data so all features have comparable scales. |
| **Telemetry Data** | Data transmitted by a drone during flight (GPS, IMU, battery, etc.). |
| **Matplotlib Animation** | Used to replay flight trajectories frame-by-frame in 2D/3D. |

---

## 🎯 Learning & Career Relevance

This project blends:

- **Drone AI / UAS Engineering**  
- **Data Science & Machine Learning**  
- **Telemetry Analysis & Visualization**

**Applications:**

- UAV safety & fault detection  
- Flight behavior research  
- Sensor reliability testing  
- Swarm or autonomous drone analysis

**Related Career Fields:**

- Drone AI Engineer  
- Autonomous Systems Researcher  
- Robotics Data Scientist  
- Aerospace Systems Analyst  

---

## 📚 Recommended Resources

### 🎥 YouTube Channels

- [StatQuest with Josh Starmer](https://www.youtube.com/user/joshstarmer) – ML explained simply  
- [ArduPilot Official Channel](https://www.youtube.com/@ardupilot) – Drone logs & telemetry  
- [sentdex](https://www.youtube.com/user/sentdex) – Python & ML projects  
- [Corey Schafer](https://www.youtube.com/user/schafer5) – Data visualization tutorials  

### 📘 Articles

- [Anomaly Detection Using Isolation Forest (Analytics Vidhya)](https://www.analyticsvidhya.com/blog/2021/10/anomaly-detection-using-isolation-forest/)  
- [ArduPilot Log Analysis Guide](https://ardupilot.org/dev/docs/log-analysis.html)  
- [Sensor Data Anomaly Detection (Towards Data Science)](https://towardsdatascience.com/anomaly-detection-for-sensor-data-using-machine-learning-b0c13f57e1c3)

---

## 🏁 Author

**Sylvester Akrong**  
📍 Drone AI & Data Science Enthusiast  
🎯 Focus: UAV autonomy, machine learning, and sensor analytics  
♱❤️‍🔥 Jeremiah 29:11
