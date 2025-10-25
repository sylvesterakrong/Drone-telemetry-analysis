import pandas as pd
import numpy as np
import os

os.makedirs("data", exist_ok=True)

n = 500
data = {
    "latitude": 37.77 + np.random.normal(0, 0.0005, n),
    "longitude": -122.42 + np.random.normal(0, 0.0005, n),
    "altitude": 50 + np.random.normal(0, 10, n),
    "imu_acc_x": np.random.normal(0, 1, n),
    "imu_gyro_x": np.random.normal(0, 0.2, n)
}

df = pd.DataFrame(data)
df.to_csv("data/test_engineered_features_labels.csv", index=False)
print("✅ Dummy training dataset created at data/test_engineered_features_labels.csv")
