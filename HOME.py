
import streamlit as st
import pickle
import pandas as pd
import numpy as np
import joblib

from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="Land IQ | Property Search",
    page_icon="🏡",
    layout="wide"
)

with open('df.pkl', 'rb') as file:
    df = pickle.load(file)

# Load preprocessor
preprocessor = joblib.load('preprocessor.pkl')

# Load XGBoost model
xgb_model = XGBRegressor()
xgb_model.load_model('xgb_model.json')

# Reconstruct the fitted pipeline
final_pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', xgb_model)
])

# Page heading
st.markdown("""
    <h1 style='text-align:center; color:#2E8B57;'>
        🏡 Search Your Desired Property
    </h1>
    <p style='text-align:center; color:gray; font-size:17px;'>
        Find your perfect property in Gurgaon
    </p>
    <hr>
""", unsafe_allow_html=True)

st.subheader("🏠 Property Details")

with st.form("property_search"):

    col1, col2, col3 = st.columns(3)

    with col1:
        property_type = st.selectbox(
            "Property Type",
            sorted(df['property_type'].dropna().unique())
        )

        bedrooms = float(st.selectbox(
            "Number of Bedrooms",
            sorted(df['bedRoom'].dropna().unique())
        ))

        bathroom = float(st.selectbox(
            "Number of Bathrooms",
            sorted(df['bathroom'].dropna().unique())
        ))

        balcony = st.selectbox(
            "Balconies",
            sorted(df['balcony'].dropna().unique())
        )

    with col2:
        sector = st.selectbox(
            "Preferred Sector",
            sorted(df['sector'].dropna().unique()),
            key='selected_sector'
        )

        property_age = st.selectbox(
            "Property Age",
            sorted(df['agePossession'].dropna().unique())
        )

        built_up_area = float(st.number_input(
            "Built-up Area (sq. ft.)",
            min_value=100.0,
            value=1000.0,
            step=50.0
        ))

        furnishing_type = st.selectbox(
            "Furnishing Type",
            sorted(df['furnishing_type'].dropna().unique())
        )

    with col3:
        servant_room = float(st.selectbox(
            "Servant Room",
            [0.0, 1.0]
        ))

        store_room = float(st.selectbox(
            "Store Room",
            [0.0, 1.0]
        ))

        luxury_category = st.selectbox(
            "Luxury Category",
            sorted(df['luxury_category'].dropna().unique())
        )

        floor_category = st.selectbox(
            "Floor Category",
            sorted(df['floor_category'].dropna().unique())
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "🔍 Predict Property Price",
        use_container_width=True
    )


if submitted:

    # Create input DataFrame
    data = [[
        property_type,
        sector,
        bedrooms,
        bathroom,
        balcony,
        property_age,
        built_up_area,
        servant_room,
        store_room,
        furnishing_type,
        luxury_category,
        floor_category
    ]]

    columns = [
        'property_type', 'sector', 'bedRoom', 'bathroom',
        'balcony', 'agePossession', 'built_up_area',
        'servant room', 'store room', 'furnishing_type',
        'luxury_category', 'floor_category'
    ]

    one_df = pd.DataFrame(data, columns=columns)

    # Display user input
    st.write("User Input:")
    st.dataframe(one_df)

    # Predict
    raw_prediction = final_pipe.predict(one_df)[0]

    base_price = np.expm1(raw_prediction)

    low = base_price - 0.10
    high = base_price + 0.10

    st.success(
        f"Predicted Price Range: ₹ {low:.2f} Crore - ₹ {high:.2f} Crore"
    )
