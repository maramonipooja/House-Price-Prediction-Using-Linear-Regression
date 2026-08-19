"""
evaluation.py

This module provides functions to evaluate the performance of our trained Linear Regression model.
It calculates standard regression metrics:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²) Score

It also saves these metrics along with explanations to a text file.
"""

import os
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def calculate_metrics(y_true, y_pred):
    """
    Computes key regression evaluation metrics: MAE, MSE, RMSE, and R² Score.
    """
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    metrics = {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2': r2
    }
    
    print("--- MODEL PERFORMANCE METRICS ---")
    print(f"Mean Absolute Error (MAE)      : ${mae:,.2f}")
    print(f"Mean Squared Error (MSE)        : {mse:,.2f}")
    print(f"Root Mean Squared Error (RMSE)  : ${rmse:,.2f}")
    print(f"R-squared Score (R²)            : {r2:.4f} ({r2*100:.2f}%)")
    print("---------------------------------\n")
    
    return metrics

def save_metrics_to_file(metrics, filepath):
    """
    Writes the model metrics and educational descriptions to a text file for the user.
    """
    dir_name = os.path.dirname(filepath)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
        
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("=========================================================\n")
        f.write("            HOUSE PRICE PREDICTION - MODEL METRICS       \n")
        f.write("=========================================================\n\n")
        
        f.write(f"Mean Absolute Error (MAE)      : ${metrics['MAE']:,.2f}\n")
        f.write(f"Mean Squared Error (MSE)        : {metrics['MSE']:,.2f}\n")
        f.write(f"Root Mean Squared Error (RMSE)  : ${metrics['RMSE']:,.2f}\n")
        f.write(f"R-squared Score (R²)            : {metrics['R2']:.4f} ({metrics['R2']*100:.2f}%)\n\n")
        
        f.write("---------------------------------------------------------\n")
        f.write("                METRIC EXPLANATIONS                      \n")
        f.write("---------------------------------------------------------\n")
        
        f.write("1. Mean Absolute Error (MAE):\n")
        f.write("   - Formula: (1/n) * Σ |y_true - y_pred|\n")
        f.write("   - Meaning: The average absolute difference between the actual and predicted values.\n")
        f.write("   - Interpretation: On average, our model's predictions deviate from the true prices by\n")
        f.write(f"     about ${metrics['MAE']:,.2f}. Lower values are better.\n\n")
        
        f.write("2. Mean Squared Error (MSE):\n")
        f.write("   - Formula: (1/n) * Σ (y_true - y_pred)²\n")
        f.write("   - Meaning: The average of the squared differences between actual and predicted values.\n")
        f.write("   - Interpretation: Penalizes larger errors more heavily due to the squaring effect.\n")
        f.write("     Useful for debugging large outliers. Lower values are better.\n\n")
        
        f.write("3. Root Mean Squared Error (RMSE):\n")
        f.write("   - Formula: √MSE\n")
        f.write("   - Meaning: The square root of the Mean Squared Error, converting the metric back to dollars.\n")
        f.write("   - Interpretation: Represents the standard deviation of the residuals. On average,\n")
        f.write(f"     predictions deviate by ${metrics['RMSE']:,.2f}. Lower values are better.\n\n")
        
        f.write("4. R-squared (R²) Score (Coefficient of Determination):\n")
        f.write("   - Formula: 1 - (SS_res / SS_tot)\n")
        f.write("   - Meaning: The proportion of the variance in the dependent variable that is predictable\n")
        f.write("     from the independent variables.\n")
        f.write(f"   - Interpretation: A value of {metrics['R2']:.4f} means that approximately {metrics['R2']*100:.2f}%\n")
        f.write("     of the variation in house prices can be explained by square footage, bedrooms,\n")
        f.write("     and bathrooms. Closer to 1.0 (100%) is better.\n\n")
        
        f.write("=========================================================\n")
        
    print(f"[INFO] Performance metrics saved successfully to: {filepath}")
