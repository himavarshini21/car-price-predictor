import streamlit as st
import pandas as pd
import pickle

# Page settings
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="centered"
)

# Load dataset
car = pd.read_csv('car data.csv')

# Load model
model = pickle.load(open('car_price_model.pkl', 'rb'))

# Custom CSS
st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.title {
    text-align: center;
    color: #ff4b4b;
    font-size: 45px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 20px;
}

.stButton>button {
    width: 100%;
    background-color: #ff4b4b;
    color: white;
    font-size: 20px;
    border-radius: 10px;
    height: 3em;
}

.stButton>button:hover {
    background-color: #ff1e1e;
    color: white;
}

.result {
    background-color: #d4edda;
    padding: 20px;
    border-radius: 10px;
    color: #155724;
    text-align: center;
    font-size: 30px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# Title
st.markdown(
    '<p class="title">🚗 Car Price Prediction</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Predict your car selling price instantly</p>',
    unsafe_allow_html=True
)

st.write("")

# Car Name
car_name = st.selectbox(
    "🚘 Select Car Name",
    sorted(car['Car_Name'].unique())
)

# Year
year = st.selectbox(
    "📅 Select Manufacturing Year",
    sorted(car['Year'].unique(), reverse=True)
)

# Present Price
present_price = st.number_input(
    "💰 Enter Present Price (in lakhs)",
    min_value=0.0,
    format="%.2f"
)

# Kilometers Driven
kms_driven = st.number_input(
    "🛣️ Enter Kilometers Driven",
    min_value=0
)

# Fuel Type
fuel_type = st.selectbox(
    "⛽ Select Fuel Type",
    car['Fuel_Type'].unique()
)

# Seller Type
seller_type = st.selectbox(
    "🏪 Seller Type",
    car['Seller_Type'].unique()
)

# Transmission
transmission = st.selectbox(
    "⚙️ Transmission Type",
    car['Transmission'].unique()
)

# Owner
owner = st.selectbox(
    "👤 Number of Previous Owners",
    sorted(car['Owner'].unique())
)

st.write("")

# Prediction Button
if st.button("💵 Predict Price"):

    input_data = pd.DataFrame(
        [[
            car_name,
            year,
            present_price,
            kms_driven,
            fuel_type,
            seller_type,
            transmission,
            owner
        ]],
        columns=[
            'Car_Name',
            'Year',
            'Present_Price',
            'Kms_Driven',
            'Fuel_Type',
            'Seller_Type',
            'Transmission',
            'Owner'
        ]
    )

    prediction = model.predict(input_data)

    st.markdown(
        f"""
        <div class="result">
        Predicted Selling Price: ₹ {round(prediction[0], 2)} Lakhs
        </div>
        """,
        unsafe_allow_html=True
    )