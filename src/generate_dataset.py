"""
generate_dataset.py

This module programmatically generates a synthetic dataset representing house prices
based on physical features (square footage, bedrooms, bathrooms). To simulate real-world
data cleaning scenarios, it intentionally injects null values, duplicate records,
and outliers.
"""

import os
import numpy as np
import pandas as pd

def generate_house_prices(n_samples=500, random_seed=42):
    """
    Generates a synthetic house price dataset with realistic relationships and
    injected data quality issues (missing values, duplicates, outliers).
    """
    np.random.seed(random_seed)
    
    # 1. Generate realistic features
    # Square footage between 800 and 4500 sq ft
    square_footage = np.random.randint(800, 4500, size=n_samples)
    
    # Bedrooms: loosely correlated with square footage
    # For every 800 sq ft, we expect roughly 1 bedroom, with a minimum of 1 and max of 6
    bedrooms = np.clip((square_footage // 800) + np.random.randint(-1, 2, size=n_samples), 1, 6)
    
    # Bathrooms: loosely correlated with bedrooms
    # Typically bathrooms are between 1 and the number of bedrooms, up to 5
    bathrooms = np.zeros(n_samples)
    for i in range(n_samples):
        max_bath = min(5, bedrooms[i] + 1)
        bathrooms[i] = np.random.choice(np.arange(1, max_bath + 0.5, 0.5))
        
    # 2. Generate target variable (Price) using a linear equation with noise
    # Base price: $50,000
    # Price per sq ft: $125
    # Price per bedroom: $20,000
    # Price per bathroom: $30,000
    # Random noise: Normal distribution (mean=0, std=$15,000)
    base_price = 50000
    price_per_sqft = 125
    price_per_bedroom = 20000
    price_per_bathroom = 30000
    noise = np.random.normal(0, 15000, size=n_samples)
    
    price = (base_price + 
             price_per_sqft * square_footage + 
             price_per_bedroom * bedrooms + 
             price_per_bathroom * bathrooms + 
             noise)
    
    # Force integers for price
    price = np.round(price).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Square_Footage': square_footage,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Price': price
    })
    
    # 3. Inject Missing Values (Nulls) - 10 values across features
    # We will choose random row indices and set feature values to None/NaN
    null_indices_sqft = np.random.choice(n_samples, 4, replace=False)
    null_indices_beds = np.random.choice(n_samples, 3, replace=False)
    null_indices_baths = np.random.choice(n_samples, 3, replace=False)
    
    df.loc[null_indices_sqft, 'Square_Footage'] = np.nan
    df.loc[null_indices_beds, 'Bedrooms'] = np.nan
    df.loc[null_indices_baths, 'Bathrooms'] = np.nan
    
    # 4. Inject Outliers - 5 anomalous records
    # Outlier 1 & 2: Huge house, extremely low price (e.g., foreclosure or error)
    df.loc[10, 'Square_Footage'] = 4400.0
    df.loc[10, 'Bedrooms'] = 5.0
    df.loc[10, 'Bathrooms'] = 4.0
    df.loc[10, 'Price'] = 120000.0
    
    df.loc[50, 'Square_Footage'] = 4800.0
    df.loc[50, 'Bedrooms'] = 6.0
    df.loc[50, 'Bathrooms'] = 5.0
    df.loc[50, 'Price'] = 135000.0
    
    # Outlier 3 & 4: Tiny house, extremely high price (e.g., ultra-luxury penthouse error)
    df.loc[100, 'Square_Footage'] = 750.0
    df.loc[100, 'Bedrooms'] = 1.0
    df.loc[100, 'Bathrooms'] = 1.0
    df.loc[100, 'Price'] = 980000.0
    
    df.loc[150, 'Square_Footage'] = 820.0
    df.loc[150, 'Bedrooms'] = 1.0
    df.loc[150, 'Bathrooms'] = 1.0
    df.loc[150, 'Price'] = 920000.0
    
    # Outlier 5: Physically implausible data (e.g., 12 bedrooms in a 900 sq ft house)
    df.loc[200, 'Square_Footage'] = 900.0
    df.loc[200, 'Bedrooms'] = 12.0
    df.loc[200, 'Bathrooms'] = 6.0
    df.loc[200, 'Price'] = 160000.0
    
    # 5. Inject Duplicates - 5 duplicate rows
    # Take random rows and append them
    dup_indices = np.random.choice(n_samples, 5, replace=False)
    duplicates = df.iloc[dup_indices].copy()
    df = pd.concat([df, duplicates], ignore_index=True)
    
    return df

if __name__ == "__main__":
    # Create dataset folder if not exists
    os.makedirs('dataset', exist_ok=True)
    
    # Generate data
    dataset_df = generate_house_prices(n_samples=500)
    
    # Save to CSV
    output_path = os.path.join('dataset', 'house_price.csv')
    dataset_df.to_csv(output_path, index=False)
    print(f"Dataset generated successfully and saved to {output_path}!")
    print(f"Shape of dataset: {dataset_df.shape}")
    print(f"Number of nulls per column:\n{dataset_df.isnull().sum()}")
    print(f"Number of duplicates: {dataset_df.duplicated().sum()}")
