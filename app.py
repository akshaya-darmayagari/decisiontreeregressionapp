import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Page configuration
st.set_page_config(
    page_title="Decision Tree Regression App",
    page_icon="🏠",
    layout="wide"
)

# Soft Ice Blue & Corporate Steel Blue Theme CSS (Dropdown safe)
st.markdown("""
<style>
/* App Main Container - Soft Ice Blue Background */
[data-testid="stAppViewContainer"] {
    background-color: #f0f5fa;
}

/* Sidebar background styling - Cool Steel Grey/Blue */
[data-testid="stSidebar"] {
    background-color: #e2ecf5;
    border-right: 1px solid #cbd5e1;
}

/* Base Headings and Text Color Configuration (Dark Slate for High Contrast on Light Background) */
h1, h2, h3, h4, h5, h6, .stMarkdown p, label, .stMetricValue, [data-testid="stHeader"] {
    color: #0f172a !important;
    font-family: 'Segoe UI', system-ui, sans-serif;
}

/* Header container with deep ocean blue border */
.hero-banner {
    background: linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%);
    padding: 35px;
    border-radius: 16px;
    border: 1px solid #cbd5e1;
    border-bottom: 4px solid #0284c7;
    box-shadow: 0px 10px 30px rgba(15, 23, 42, 0.05);
    margin-bottom: 30px;
    text-align: center;
}

.hero-banner h1 {
    color: #0369a1 !important;
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 36px;
    font-weight: 700;
    margin-bottom: 5px;
}

.hero-banner p {
    color: #475569 !important;
    font-size: 15px;
}

/* Styled metric card panels - Clean White Cards with slate borders */
div[data-testid="metric-container"] {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
}

/* Card panels for organizing inputs */
.input-card {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 20px;
}

/* DataFrame styling */
.stDataFrame {
    background-color: white !important;
    border-radius: 8px;
}

/* Main action buttons styled in Professional Blue gradient */
.stButton > button {
    background: linear-gradient(135deg, #0284c7, #0369a1);
    color: #ffffff !important;
    font-weight: 700;
    border-radius: 8px;
    padding: 12px 30px;
    border: none;
    cursor: pointer;
    box-shadow: 0px 4px 15px rgba(3, 105, 161, 0.2);
    transition: all 0.2s ease;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #0369a1, #1d4ed8);
    box-shadow: 0px 6px 20px rgba(3, 105, 161, 0.3);
    transform: translateY(-1px);
}
</style>
""", unsafe_allow_html=True)

# Hero Banner
st.markdown("""
<div class="hero-banner">
    <h1>CALIFORNIA REAL ESTATE PRICING MODEL</h1>
    <p>Tuned Decision Tree Regressor • Structural & Demographic Value Forecaster</p>
</div>
""", unsafe_allow_html=True)

# Load artifacts
try:
    model = pickle.load(open("models/dt_reg_model.pkl", "rb"))
    scaler = pickle.load(open("models/scaler.pkl", "rb"))
except FileNotFoundError:
    st.error("Model artifacts not found. Please run model_training.py first to generate the pkl files.")
    st.stop()

# Load Dataset
try:
    df = pd.read_csv("data/california_housing.csv")
except FileNotFoundError:
    st.error("Dataset not found in data/california_housing.csv. Please place the file in the correct directory.")
    st.stop()

# Persistent model configurations displayed in the sidebar
with st.sidebar:
    st.markdown("### Model Details")
    st.info(f"**Split Criterion:** {model.criterion.upper()}")
    st.info(f"**Max Tree Depth:** {model.max_depth}")
    st.info(f"**Min Leaf Samples:** {model.min_samples_leaf}")
    st.info(f"**Min Split Samples:** {model.min_samples_split}")
    st.markdown("---")
    st.write("Designed for real estate appraisal and demographic risk teams.")

# Top horizontal navigation tabs
tab_dashboard, tab_analytics, tab_diagnostics, tab_calculator = st.tabs([
    "📊 Executive Summary", 
    "🔎 Feature Distributions", 
    "⚙️ Decision Metrics", 
    "🔮 Price Estimator"
])

# ========================================
# TAB 1: EXECUTIVE SUMMARY
# ========================================
with tab_dashboard:
    st.subheader("High-Level Dataset Metrics")
    average_value = df["Price"].mean() * 100000

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Properties Analyzed", f"{df.shape[0]:,}")
    col2.metric("Features Investigated", df.shape[1] - 1)
    col3.metric("Average Home Value", f"${average_value:,.2f}")
    col4.metric("Target Variable", "Median House Value")

    st.markdown("---")
    
    st.subheader("Raw Data Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Statistical Variance Summary")
    st.dataframe(df.describe(), use_container_width=True)

# ========================================
# TAB 2: PORTFOLIO ANALYTICS (EDA)
# ========================================
with tab_analytics:
    st.subheader("Feature Distributions")
    selected_feature = st.selectbox("Select Feature to Visualize", df.columns[:-1])
            
    fig, ax = plt.subplots(figsize=(8, 3.5), facecolor="#f0f5fa")
    ax.set_facecolor("#ffffff")
    ax.hist(df[selected_feature], bins=30, alpha=0.8, color="#0284c7", edgecolor="black")
    ax.tick_params(colors='#0f172a')
    ax.spines['bottom'].set_color('#475569')
    ax.spines['left'].set_color('#475569')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_title(f"Distribution of {selected_feature}", color='#0f172a', fontsize=12)
    st.pyplot(fig)

# ========================================
# TAB 3: DECISION METRICS (DIAGNOSTICS)
# ========================================
with tab_diagnostics:
    st.subheader("Decision Tree Regression Diagnostic Statistics")
    
    X = df.drop("Price", axis=1)
    y = df["Price"]
    
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_test_scaled = scaler.transform(X_test)
    pred = model.predict(X_test_scaled)

    mae = mean_absolute_error(y_test, pred)
    mse = mean_squared_error(y_test, pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, pred)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Mean Absolute Error (MAE)", f"{mae:.3f}")
    col2.metric("Mean Squared Error (MSE)", f"{mse:.3f}")
    col3.metric("Root Mean Squared Error (RMSE)", f"{rmse:.3f}")
    col4.metric("R² Score (Variance Explained)", f"{r2 * 100:.2f}%")

    st.markdown("---")
    
    col_plot, col_imp = st.columns([1, 1])
    
    with col_plot:
        st.subheader("Actual vs Predicted House Values")
        fig, ax = plt.subplots(facecolor="#f0f5fa")
        ax.set_facecolor("#ffffff")
        ax.scatter(y_test, pred, alpha=0.2, color="#0284c7")
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        ax.set_xlabel("Actual Price ($100k)", color='#0f172a')
        ax.set_ylabel("Predicted Price ($100k)", color='#0f172a')
        ax.tick_params(colors='#0f172a')
        st.pyplot(fig)
        
    with col_imp:
        st.subheader("Relative Feature Importance")
        importance_vals = model.feature_importances_
        feature_names = X.columns
        importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importance_vals})
        importance_df = importance_df.sort_values(by="Importance", ascending=True)

        fig, ax = plt.subplots(figsize=(6, 5.2), facecolor="#f0f5fa")
        ax.set_facecolor("#ffffff")
        ax.barh(importance_df["Feature"], importance_df["Importance"], color="#0284c7")
        ax.tick_params(colors='#0f172a')
        ax.spines['bottom'].set_color('#475569')
        ax.spines['left'].set_color('#475569')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        st.pyplot(fig)

# ========================================
# TAB 4: REAL-TIME ESTIMATOR
# ========================================
with tab_calculator:
    st.subheader("Estimate Median California Property Value")
    st.write("Modify the demographic and geographic variables below to evaluate real-time model projections.")
    st.markdown("<br>", unsafe_allow_html=True)

    # Inputs organized into three logical cards
    col_dem, col_fin, col_rel = st.columns(3)

    with col_dem:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='color: #0f172a !important;'>📈 Demographic Profile</h3>", unsafe_allow_html=True)
        med_inc = st.slider("Median Block Income ($10k scale)", 0.5, 15.0, 3.5, step=0.1)
        population = st.slider("Block Population Count", 3, 35000, 1500)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_fin:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='color: #0f172a !important;'>🏢 Structural Profile</h3>", unsafe_allow_html=True)
        house_age = st.slider("Median Property Age (Years)", 1, 52, 28)
        ave_rooms = st.slider("Average Rooms Per Household", 1.0, 15.0, 5.2, step=0.1)
        ave_bedrooms = st.slider("Average Bedrooms Per Household", 0.5, 5.0, 1.1, step=0.1)
        ave_occup = st.slider("Average Household Occupancy", 0.8, 10.0, 3.0, step=0.1)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_rel:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='color: #0f172a !important;'>📍 Geographic Profile</h3>", unsafe_allow_html=True)
        latitude = st.slider("Block Latitude Coordinates", 32.5, 42.5, 35.5, step=0.1)
        longitude = st.slider("Block Longitude Coordinates", -124.3, -114.3, -119.5, step=0.1)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Run evaluation
    if st.button("CALCULATE PROPERTY VALUATION", use_container_width=True):
        # Align inputs in exact feature order used during training:
        # MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude
        data_row = np.array([[
            med_inc, house_age, ave_rooms, ave_bedrooms, 
            population, ave_occup, latitude, longitude
        ]])

        scaled_row = scaler.transform(data_row)
        prediction = model.predict(scaled_row)[0]

        # Convert standardized target value to actual dollar scale
        predicted_dollars = prediction * 100000

        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #0284c7, #0369a1);
            padding: 30px;
            border-radius: 12px;
            text-align: center;
            font-size: 26px;
            font-weight: 700;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
            color: white;">
            Estimated Median Property Value:<br>
            ${predicted_dollars:,.2f}
        </div>
        """, unsafe_allow_html=True)
        
        st.balloons()