"""
data_preprocessing.py

This module contains the logic for loading, cleaning, and preprocessing the raw house price dataset.
It handles missing values, removes duplicates, and filters out mathematical outliers
using the Interquartile Range (IQR) method.
"""

import os
import pandas as pd
import numpy as np

def load_data(file_path):
    """
    Loads the raw CSV dataset.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at: {file_path}")
    
    df = pd.read_csv(file_path)
    print(f"[INFO] Loaded dataset from {file_path}. Shape: {df.shape}")
    return df

def clean_data(df):
    """
    Cleans the dataset by handling null values and removing duplicates.
    - Imputes numerical missing values with the median.
    - Removes duplicate rows.
    """
    df_clean = df.copy()
    
    # 1. Check for missing values
    null_counts = df_clean.isnull().sum()
    print(f"[INFO] Initial missing values per column:\n{null_counts}")
    
    # 2. Impute missing values
    # For Square_Footage, Bedrooms, Bathrooms, and Price, we use median imputation.
    # We round the imputed values for discrete variables (Bedrooms, Bathrooms).
    for col in df_clean.columns:
        if df_clean[col].isnull().any():
            median_val = df_clean[col].median()
            # If the column is Bedrooms, let's keep it an integer
            if col in ['Bedrooms', 'Bathrooms']:
                median_val = round(median_val)
            df_clean[col] = df_clean[col].fillna(median_val)
            print(f"[INFO] Imputed missing values in '{col}' with median: {median_val}")
            
    # 3. Check and remove duplicates
    duplicate_count = df_clean.duplicated().sum()
    if duplicate_count > 0:
        df_clean = df_clean.drop_duplicates().reset_index(drop=True)
        print(f"[INFO] Removed {duplicate_count} duplicate rows. New shape: {df_clean.shape}")
    else:
        print("[INFO] No duplicate rows found.")
        
    return df_clean

def detect_outliers_iqr(df, column):
    """
    Detects outliers in a specific column using the Interquartile Range (IQR) method.
    Formula:
        IQR = Q3 - Q1
        Lower Bound = Q1 - 1.5 * IQR
        Upper Bound = Q3 + 1.5 * IQR
    Returns:
        A boolean series where True indicates the row is an outlier.
    """
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
    print(f"[INFO] Column '{column}' - IQR: {iqr:.2f}, Lower Bound: {lower_bound:.2f}, Upper Bound: {upper_bound:.2f}")
    return outliers

def remove_outliers(df, columns):
    """
    Removes outliers from the dataset based on a list of columns using the IQR method.
    """
    df_no_outliers = df.copy()
    initial_rows = len(df_no_outliers)
    
    # We will identify outliers in each specified column and drop those rows
    combined_outliers = pd.Series(False, index=df_no_outliers.index)
    for col in columns:
        outliers = detect_outliers_iqr(df_no_outliers, col)
        combined_outliers = combined_outliers | outliers
        print(f"[INFO] Found {outliers.sum()} outliers in column '{col}'.")
        
    df_no_outliers = df_no_outliers[~combined_outliers].reset_index(drop=True)
    removed_rows = initial_rows - len(df_no_outliers)
    print(f"[INFO] Removed a total of {removed_rows} outliers. New shape: {df_no_outliers.shape}")
    
    return df_no_outliers

def rename_columns(df):
    """
    Standardizes column names if needed. In our case, columns are already:
    'Square_Footage', 'Bedrooms', 'Bathrooms', 'Price'.
    We can make sure they are exactly standard Python snake_case or title case.
    We will keep them as is since they are already descriptive, but ensure correct types.
    """
    # Ensure proper data types
    df['Square_Footage'] = df['Square_Footage'].astype(float)
    df['Bedrooms'] = df['Bedrooms'].astype(int)
    df['Bathrooms'] = df['Bathrooms'].astype(float)
    df['Price'] = df['Price'].astype(float)
    return df

def preprocess_pipeline(file_path):
    """
    Executes the entire preprocessing pipeline.
    """
    print("--- STARTING DATA PREPROCESSING ---")
    df = load_data(file_path)
    df_clean = clean_data(df)
    
    # We will remove outliers based on Square_Footage and Price (our primary regression features)
    df_no_outliers = remove_outliers(df_clean, ['Square_Footage', 'Price'])
    df_final = rename_columns(df_no_outliers)
    
    print(f"[INFO] Preprocessing pipeline complete. Cleaned shape: {df_final.shape}")
    print("--- DATA PREPROCESSING COMPLETE ---\n")
    return df_final

if __name__ == "__main__":
    # Test preprocessing directly
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='dataset/house_price.csv')
    args = parser.parse_args()
    
    try:
        cleaned_df = preprocess_pipeline(args.input)
        print(cleaned_df.head())
    except Exception as e:
        print(f"[ERROR] Preprocessing failed: {e}")
