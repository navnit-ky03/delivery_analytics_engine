import streamlit as st
import pandas as pd
import joblib

st.title("🔮 Real-Time Delivery Duration Predictor")
st.markdown("Select order variables to estimate fulfillment time using the trained XGBoost model.")

# Load Model & Pipeline with Resource Caching
@st.cache_resource
def load_model_artifacts():
    model = joblib.load("model/time_model.pkl")
    pipeline = joblib.load("model/time_pipeline.pkl")
    return model, pipeline

try:
    model, pipeline = load_model_artifacts()
except Exception as e:
    st.error("Failed to load model artifacts. Verify 'model/time_model.pkl' and 'model/time_pipeline.pkl' exist.")
    st.stop()

# User Input Form
with st.form("prediction_form"):
    st.subheader("Order & Delivery Details")
    col1, col2 = st.columns(2)
    
    with col1:
        company = st.selectbox("Company", ["Amazon Now", "Blinkit", "Big Basket", "Dunzo", "Flipkart Minutes", "Jio Mart", "Swiggy Instamart", "Zepto"])
        city = st.selectbox("City", ["Amritsar", "Bengluru", "Chennai", "Delhi", "Gurgaon", "Haridwar", "Hyderabad", "Jaipur", "Kolkata", "Mumbai", "Noida", "Pune"])
        product_category = st.selectbox("Product Category", ["Groceries", "Electronics", "Personal Care", "Snacks & Beverages", "Household Staples"])
        payment_method = st.selectbox("Payment Method", ["UPI", "Credit Card", "Debit Card", "Cash on Delivery", "Wallet"])

    with col2:
        customer_age = st.slider("Customer Age", 18, 75, 28)
        order_value = st.number_input("Order Value (₹)", min_value=10.0, max_value=10000.0, value=450.0, step=10.0)
        distance_km = st.slider("Delivery Distance (Km)", 0.5, 25.0, 3.5, step=0.1)
        items_count = st.slider("Number of Items", 1, 30, 4)

    submit = st.form_submit_button("Predict Delivery Time 🚚", use_container_width=True)

if submit:
    # Build Single-Row DataFrame matching feature names
    input_data = pd.DataFrame([{
        "Customer_Age": customer_age,
        "Order_Value": order_value,
        "Distance_Km": distance_km,
        "Items_Count": items_count,
        "Company": company,
        "City": city,
        "Product_Category": product_category,
        "Payment_Method": payment_method
    }])

    # Transform and Predict
    transformed_input = pipeline.transform(input_data)
    prediction = model.predict(transformed_input)[0]

    st.success(f"⏱️ Estimated Delivery Time: **{prediction:.1f} Minutes**")