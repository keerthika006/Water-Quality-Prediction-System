
import streamlit as st
import pandas as pd
import joblib

# Load trained model
loaded_model = joblib.load("water_potability_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Water Quality Prediction",
    page_icon="💧",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.main-title {
    font-size: 36px;
    font-weight: bold;
    color: #168aad;
}
.subtitle {
    font-size: 17px;
    color: gray;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("💧 Water Quality")
    st.write("Machine Learning Prediction System")
    st.divider()

    st.subheader("About Project")
    st.write(
        "This project uses Machine Learning to predict "
        "whether a water sample is potable or non-potable."
    )

    st.subheader("Model Information")
    st.write("Algorithm: Logistic Regression")
    st.write("Input Features: 9")
    st.write("Target: Potability")

    st.divider()
    st.caption("Developed using Python and Streamlit")

# Main heading
st.markdown(
    '<p class="main-title">💧 Water Quality Prediction Dashboard</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Enter water parameters to generate a prediction.</p>',
    unsafe_allow_html=True
)

st.info(
    "Educational project only. This prediction cannot certify that "
    "water is safe to drink. Laboratory testing is essential."
)

# Input section
st.header("🔬 Water Quality Parameters")

col1, col2, col3 = st.columns(3)

with col1:
    ph = st.number_input("pH", value=7.2)
    hardness = st.number_input("Hardness", value=180.0)
    solids = st.number_input("Solids", value=15000.0)

with col2:
    chloramines = st.number_input("Chloramines", value=7.0)
    sulfate = st.number_input("Sulfate", value=300.0)
    conductivity = st.number_input("Conductivity", value=400.0)

with col3:
    organic_carbon = st.number_input("Organic Carbon", value=10.0)
    trihalomethanes = st.number_input("Trihalomethanes", value=70.0)
    turbidity = st.number_input("Turbidity", value=4.0)

st.divider()

# Prediction
if st.button("🔍 Predict Water Quality", use_container_width=True):

    new_data = pd.DataFrame([{
        "ph": ph,
        "Hardness": hardness,
        "Solids": solids,
        "Chloramines": chloramines,
        "Sulfate": sulfate,
        "Conductivity": conductivity,
        "Organic_carbon": organic_carbon,
        "Trihalomethanes": trihalomethanes,
        "Turbidity": turbidity
    }])

    prediction = loaded_model.predict(new_data)[0]
    probabilities = loaded_model.predict_proba(new_data)[0]

    non_potable = probabilities[0] * 100
    potable = probabilities[1] * 100

    st.header("📊 Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric("Non-Potable Probability", f"{non_potable:.2f}%")

    with result_col2:
        st.metric("Potable Probability", f"{potable:.2f}%")

    if prediction == 1:
        st.success("Predicted Class: Potable Water")
    else:
        st.error("Predicted Class: Non-Potable Water")

    # Probability chart
    st.subheader("Probability Comparison")

    probability_data = pd.DataFrame({
        "Water Category": ["Non-Potable", "Potable"],
        "Probability (%)": [non_potable, potable]
    })

    st.bar_chart(
        probability_data,
        x="Water Category",
        y="Probability (%)"
    )

    # Uncertainty warning
    if abs(probabilities[1] - 0.5) < 0.10:
        st.warning(
            "The prediction is uncertain. Do not rely on this result "
            "to determine actual drinking-water safety."
        )

    st.caption(
        "These probabilities are model outputs, not verified measures "
        "of actual water safety."
    )
