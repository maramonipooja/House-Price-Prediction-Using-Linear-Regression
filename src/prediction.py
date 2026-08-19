"""
prediction.py

This module contains utilities to load the trained Linear Regression model and
make predictions. It supports both single predictions (e.g., for custom user input)
and batch predictions on standard DataFrames.
"""

import os
import joblib
import pandas as pd
import numpy as np

def load_model(filepath):
    """
    Loads the trained model object from the specified pickle file path.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Trained model not found at: {filepath}")
    
    model = joblib.load(filepath)
    print(f"[INFO] Model successfully loaded from {filepath}")
    return model

def predict_price(model, square_footage, bedrooms, bathrooms):
    """
    Predicts the house price for a single set of inputs.
    Inputs:
        model: Trained Linear Regression model
        square_footage: float
        bedrooms: int
        bathrooms: float
    Returns:
        predicted_price: float
    """
    # Create a 2D array or DataFrame for the prediction input
    # Columns must match the training features order exactly:
    # ['Square_Footage', 'Bedrooms', 'Bathrooms']
    input_data = pd.DataFrame([{
        'Square_Footage': float(square_footage),
        'Bedrooms': int(bedrooms),
        'Bathrooms': float(bathrooms)
    }])
    
    # Predict price
    predicted_price = model.predict(input_data)[0]
    return predicted_price

def predict_batch(model, X_test):
    """
    Generates predictions for a batch DataFrame of features.
    """
    print(f"[INFO] Generating batch predictions for {len(X_test)} records...")
    predictions = model.predict(X_test)
    return predictions

def save_predictions_csv(X_test, y_test, y_pred, filepath):
    """
    Saves predictions alongside features and actual values for review.
    """
    dir_name = os.path.dirname(filepath)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
        
    results_df = X_test.copy()
    results_df['Actual_Price'] = y_test
    results_df['Predicted_Price'] = np.round(y_pred, 2)
    results_df['Absolute_Error'] = np.abs(y_test - y_pred)
    
    # Force float formats for error percentages
    results_df['Percentage_Error'] = np.round((results_df['Absolute_Error'] / results_df['Actual_Price']) * 100, 2)
    
    results_df.to_csv(filepath, index=False)
    print(f"[INFO] Saved test prediction results to {filepath}")
    return results_df
