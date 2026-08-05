import streamlit as st

# Global page configuration
st.set_page_config(
    page_title="Quick-Commerce Logistics Engine",
    page_icon="🚚",
    layout="wide"
)


dashboard_page = st.Page("app_pages/page1.py", title="Operations Dashboard", icon="📊")
predictor_page = st.Page("app_pages/page2.py", title="Delivery Time Predictor", icon="🔮")


pg = st.navigation(
    {
        "Analytics": [dashboard_page],
        "Machine Learning": [predictor_page]
    }
)

pg.run()