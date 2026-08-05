# 🚚 Quick-Commerce Delivery Performance & Intelligence System

An end-to-end Machine Learning and Analytics platform that evaluates multi-city quick-commerce operations and predicts order delivery durations in real-time. 

This project combines an **Executive Operational Dashboard** for business intelligence with a production-grade **XGBoost Inference Engine** housed within a unified, multi-page Streamlit web application.

---

## 📌 Features

- **📊 Executive Operations Dashboard:**
  - **KPI Cards:** Live metrics for Gross Revenue (GMV), Total Completed Orders, Average Delivery Speed, and Top Revenue Markets.
  - **Speed Heatmap Matrix:** A 2D matrix visualizing delivery speed bottlenecks across 12 cities and 8 delivery companies.
  - **Market Share Breakdown:** Horizontal stacked bar charts detailing order volume distribution by city and provider.
  - **Revenue Analytics:** Grouped financial comparisons across regional markets.

- **🔮 Real-Time Delivery Duration Predictor:**
  - Interactive input form (Distance, Items Count, Order Value, Customer Age, City, Company, Category, Payment Method).
  - Preprocessing pipeline using Scikit-Learn `ColumnTransformer` (Standard Scaling & One-Hot Encoding).
  - High-precision prediction powered by a fine-tuned XGBoost Regressor.

- **📓 Exploratory Analysis & Prototyping Notebook:**
  - Interactive EDA, feature analysis, and chart prototyping prior to application deployment.

---

## 📁 Repository Structure

```text
delivery-analytics-engine/
├── app.py                         # Main entry point & Streamlit multi-page router
├── dashboard_prototyping.ipynb    # Jupyter Notebook for EDA & visual prototyping
├── app_pages/
│   ├── page1.py                   # Dashboard page (KPIs + Plotly visuals)
│   └── page2.py                   # ML Inference page
├── ML_FILES/
│   ├── train.py                   # Model training & pipeline export script
│   ├── eval.py                    # Model evaluation & metrics script
│   └── predict.py                 # Batch prediction utility module
├── data/
│   ├── clean_data.csv             # Primary dataset
│   └── evaluation_data.csv        # Saved test split for offline evaluation
├── model/
│   ├── time_model.pkl             # Trained XGBoost regressor artifact
│   └── time_pipeline.pkl          # Scikit-Learn preprocessing pipeline
├── requirements.txt               # Python package dependencies
└── README.md                      # Project documentation