"""
train_model.py

This module handles splitting the dataset into training and testing sets, training the
Linear Regression model using Scikit-Learn, and saving the trained model object
to disk using Joblib.
"""

import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

def split_data(df, target_col='Price', test_size=0.2, random_state=42):
    """
    Splits the dataset into training and testing sets.
    Features (X): Square_Footage, Bedrooms, Bathrooms
    Target (Y): Price
    """
    # Features are all columns except the target
    feature_cols = [col for col in df.columns if col != target_col]
    
    X = df[feature_cols]
    y = df[target_col]
    
    print(f"[INFO] Features selected: {feature_cols}")
    print(f"[INFO] Target variable selected: {target_col}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"[INFO] Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test

def train_linear_regression(X_train, y_train):
    """
    Instantiates and trains a Linear Regression model on the training data.
    """
    print("[INFO] Initializing Scikit-Learn LinearRegression model...")
    model = LinearRegression()
    
    print("[INFO] Training the model (fitting coefficients)...")
    model.fit(X_train, y_train)
    
    # Print the learned parameters
    print(f"[INFO] Model training complete.")
    print(f"[INFO] Learned Intercept (c): {model.intercept_:.2f}")
    for feature, coef in zip(X_train.columns, model.coef_):
        print(f"[INFO] Learned Coefficient for '{feature}' (m): {coef:.2f}")
        
    return model

def save_model(model, filepath):
    """
    Saves the trained model to disk as a pickle file using joblib.
    """
    # Ensure directory exists
    dir_name = os.path.dirname(filepath)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
        
    joblib.dump(model, filepath)
    print(f"[INFO] Model successfully saved to: {filepath}")

if __name__ == "__main__":
    # Test model training on a dummy dataset or placeholder
    import pandas as pd
    dummy_data = pd.DataFrame({
        'Square_Footage': [1000, 1500, 2000, 2500, 3000],
        'Bedrooms': [2, 3, 3, 4, 4],
        'Bathrooms': [1, 2, 2, 2.5, 3],
        'Price': [150000, 220000, 280000, 350000, 420000]
    })
    X_tr, X_te, y_tr, y_te = split_data(dummy_data)
    lr_model = train_linear_regression(X_tr, y_tr)
    save_model(lr_model, 'models/test_model.pkl')
