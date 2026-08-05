from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os
import joblib 
import pandas as pd
import numpy as np

MODEL_FILE = "model/time_model.pkl"
PIPELINE_FILE = "model/time_pipeline.pkl"
EVAL_DATA = "data/evaluation_data.csv"

if not os.path.exists(MODEL_FILE) or not os.path.exists(PIPELINE_FILE):
    raise FileNotFoundError("Model or Pipeline file missing. Try running train.py first")
if not os.path.exists(EVAL_DATA):
    raise FileNotFoundError("Evaluation Dataset not found")

x_test = pd.read_csv(EVAL_DATA)
y_actual = x_test["Delivery_Time_Min"].copy()
x_test = x_test.drop("Delivery_Time_Min",axis=1)
model = joblib.load(MODEL_FILE)
pipeline = joblib.load(PIPELINE_FILE)
x_prepared = pipeline.transform(x_test)
y_pred = model.predict(x_prepared)
mae = mean_absolute_error(y_actual,y_pred)
mse = mean_squared_error(y_actual, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_actual, y_pred)
r2_percentage = r2 * 100

print("=== MODEL PERFORMANCE METRICS ===")
print(f"Mean Absolute Error (MAE)     : {mae:.2f} minutes")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} minutes")
print(f"R-squared Score (R²)          : {r2_percentage:.2f}%")
print("================================")
