import os 
import joblib
import pandas as pd


MODEL_FILE = "model/time_model.pkl"
PIPELINE_FILE = "model/time_pipeline.pkl"

if not os.path.exists(MODEL_FILE) or not os.path.exists(PIPELINE_FILE):
    raise FileNotFoundError("Model or Pipeline files were missing")
def prediction(input_data):
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)
    transformed_data = pipeline.transform(input_data)
    predicted_data = model.predict(transformed_data)
    results = input_data.copy()
    results["Delivery_Time_Min"] = predicted_data
    
    return results

test_data = pd.read_csv("data/evaluation_data.csv")
test_data = test_data.drop("Delivery_Time_Min",axis=1)

output = prediction(test_data)
print(output)