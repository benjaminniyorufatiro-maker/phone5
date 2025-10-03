# -*- coding: utf-8 -*-
"""
Created on Sat Sep 27 20:39:59 2025

@author: user
"""

import pickle
import pandas as pd
import numpy as np
import streamlit as st

# Load the trained model
with open('phone_sales_data.pkl', 'rb') as file:
    loaded_model = pickle.load(file)


# Function to predict phone price
def phone_price_prediction(screen_size, ram, storage, battery_capacity, camera_quality):
    new_phone = pd.DataFrame([{
        'Screen Size (inches)': screen_size,
        'RAM (GB)': ram,
        'Storage (GB)': storage,
        'Battery Capacity (mAh)': battery_capacity,
        'Camera Quality (MP)': camera_quality
    }])
    predicted_price = loaded_model.predict(new_phone)
    return predicted_price[0]

# Main Streamlit app
def main():
    st.title('📱 Phone Price Prediction App')

    # Input fields
    screen_size = st.text_input('Enter the Screen Size (e.g., 6.2)')
    ram = st.text_input('Enter the RAM (e.g., 4)')
    storage = st.text_input('Enter the Storage (e.g., 64)')
    battery_capacity = st.text_input('Enter the Battery Capacity (e.g., 4000)')
    camera_quality = st.text_input('Enter the Camera Quality (e.g., 48)')

    if st.button('Predict Price'):
        try:
            # Convert inputs to numeric
            screen_size = float(screen_size)
            ram = int(ram) 
            storage = int(storage)
            battery_capacity = int(battery_capacity)
            camera_quality = int(camera_quality)

            # Get prediction
            price = phone_price_prediction(screen_size, ram, storage, battery_capacity, camera_quality)
            st.success(f'💰 The predicted price for the phone is: ${price:.2f}')
        except ValueError:
            st.error("⚠️ Please enter valid numeric values for all fields.")

if __name__ == "__main__":
    main()
