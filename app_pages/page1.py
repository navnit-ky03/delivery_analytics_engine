import streamlit as st
import pandas as pd
import plotly.express as px

st.title("📊 Quick Commerce Operations Dashboard")
st.markdown("Analyze delivery speeds, order volumes, and revenue distributions across cities.")

# 1. Load Data with Caching
@st.cache_data
def load_data():
    df = pd.read_csv("data/clean_data.csv")
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("Dataset missing at 'data/clean_data.csv'.")
    st.stop()

# 2. Sidebar Filters
st.sidebar.header("Filter Options")

cities = st.sidebar.multiselect(
    "Select Cities:",
    options=sorted(df["City"].unique()),
    default=sorted(df["City"].unique())
)

companies = st.sidebar.multiselect(
    "Select Companies:",
    options=sorted(df["Company"].unique()),
    default=sorted(df["Company"].unique())
)

filtered_df = df[(df["City"].isin(cities)) & (df["Company"].isin(companies))]

if filtered_df.empty:
    st.warning("No records match the selected filters.")
    st.stop()


summary_df = filtered_df.groupby(["Company", "City"]).agg(
    Avg_Delivery_Min=("Delivery_Time_Min", "mean"),
    Total_Orders=("Order_Value", "count"),
    Total_Revenue=("Order_Value", "sum")
).reset_index()

summary_df["Avg_Delivery_Min"] = summary_df["Avg_Delivery_Min"].round(1)
summary_df["Total_Revenue"] = summary_df["Total_Revenue"].round(2)


st.subheader("Key Operational Metrics")
col1, col2, col3, col4 = st.columns(4)

total_revenue = filtered_df["Order_Value"].sum()
total_orders = len(filtered_df)
avg_speed = filtered_df["Delivery_Time_Min"].mean()
top_city = summary_df.groupby("City")["Total_Revenue"].sum().idxmax()

col1.metric("Gross Revenue (GMV)", f"₹{total_revenue:,.2f}")
col2.metric("Total Completed Orders", f"{total_orders:,}")
col3.metric("Avg Delivery Speed", f"{avg_speed:.1f} Mins")
col4.metric("Top Revenue Market", top_city)

st.divider()


r1_col1, r1_col2 = st.columns(2)

with r1_col1:
    st.subheader("Delivery Speed Heatmap Matrix (Mins)")
    speed_matrix = summary_df.pivot(index="Company", columns="City", values="Avg_Delivery_Min")
    fig_heatmap = px.imshow(
        speed_matrix,
        labels=dict(x="City", y="Company", color="Avg Speed"),
        text_auto=".1f",
        color_continuous_scale="Reds_r"
    )
    fig_heatmap.update_layout(height=450, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig_heatmap, use_container_width=True)

with r1_col2:
    st.subheader("Completed Orders Volume Share")
    fig_volume = px.bar(
        summary_df,
        y="City",
        x="Total_Orders",
        color="Company",
        orientation="h",
        barmode="stack",
        labels={"Total_Orders": "Orders Count", "City": "City"},
        color_discrete_sequence=px.colors.qualitative.Prism
    )
    fig_volume.update_layout(height=450, yaxis={'categoryorder':'total ascending'}, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig_volume, use_container_width=True)

# Row 2: Revenue Comparison
st.subheader("Gross Revenue Comparison across Markets")
fig_revenue = px.bar(
    summary_df,
    x="City",
    y="Total_Revenue",
    color="Company",
    barmode="group",
    text_auto=".2s",
    labels={"Total_Revenue": "Total Revenue (₹)", "City": "City"},
    color_discrete_sequence=px.colors.qualitative.Bold
)
fig_revenue.update_layout(height=450, xaxis_tickangle=-45)
st.plotly_chart(fig_revenue, use_container_width=True)