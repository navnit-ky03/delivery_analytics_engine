import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

MODEL_FILE = "model/time_model.pkl"
PIPELINE_FILE = "model/time_pipeline.pkl"
TRAIN_DATA = "data/clean_data.csv"
def build_pipeline(num_attribs,cat_attribs):
    num_pipeline = Pipeline([
        ("scalar",StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ("encoder",OneHotEncoder(handle_unknown="ignore"))
    ])
    full_pipeline = ColumnTransformer([
        ("num",num_pipeline,num_attribs),
        ("cat",cat_pipeline,cat_attribs)
    ])
    return full_pipeline


if not os.path.exists(MODEL_FILE):
    print("Reading Data")
    df = pd.read_csv(TRAIN_DATA)
    x = df.drop("Delivery_Time_Min",axis=1).copy()
    y = df["Delivery_Time_Min"].copy()
    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
    num_attribs = ["Customer_Age","Order_Value","Distance_Km","Items_Count"]
    cat_attribs = ["Company","City","Product_Category","Payment_Method"]
    pipeline = build_pipeline(num_attribs,cat_attribs)
    
    print("Passing Data Through Pipeline")
    x_prepared = pipeline.fit_transform(x_train)
    model = xgb.XGBRegressor(
        n_estimators=150,
        max_depth=7,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    print("Started Training")
    model.fit(x_prepared,y_train)
    
    joblib.dump(model,MODEL_FILE)
    joblib.dump(pipeline,PIPELINE_FILE)
    
    print("Model and Pipeline Saved")
    EVALUATION_DATA = x_test.copy()
    EVALUATION_DATA["Delivery_Time_Min"] = y_test.copy()
    EVALUATION_DATA.to_csv("data/evaluation_data.csv",index=False)
    