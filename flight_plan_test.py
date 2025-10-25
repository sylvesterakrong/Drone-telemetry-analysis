import pandas as pd
import numpy as np
import os

os.makedirs("data", exist_ok=True)

n = 200
data = {
    "latitude": 37.77 + np.random.normal(0, 0.0005, n),
    "longitude": -122.42 + np.random.normal(0, 0.0005, n),
    "altitude": 50 + np.random.normal(0, 8, n),
    "imu_acc_x": np.random.normal(0, 1, n),
    "imu_gyro_x": np.random.normal(0, 0.2, n)
}

pd.DataFrame(data).to_csv("data/new_flight_data.csv", index=False)
print("✅ New test flight created at data/new_flight_data.csv")
