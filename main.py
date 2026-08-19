"""
main.py

This is the main orchestration script that runs the entire end-to-end Machine Learning pipeline
for the House Price Prediction project.

It performs the following steps:
1. Generates the synthetic dataset with data quality issues.
2. Loads, cleans, and preprocesses the dataset (handling nulls, duplicates, outliers).
3. Conducts Exploratory Data Analysis (EDA) and saves professional plots.
4. Splits the dataset into Training (80%) and Testing (20%) sets.
5. Trains a Linear Regression model and saves it to disk.
6. Evaluates the model on test data, computing MAE, MSE, RMSE, and R² scores.
7. Saves the performance metrics and model coefficients.
8. Visualizes the regression results (Actual vs. Predicted, Residual plots, Coefficients).
9. Predicts prices for custom sample houses and displays them in a formatted table.
"""

import os
import pandas as pd
import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

# Import modular components from src package
from src.generate_dataset import generate_house_prices
from src.data_preprocessing import preprocess_pipeline
from src.visualization import plot_eda, plot_results
from src.train_model import split_data, train_linear_regression, save_model
from src.prediction import predict_batch, predict_price, save_predictions_csv
from src.evaluation import calculate_metrics, save_metrics_to_file

# Initialize Rich Console for beautiful print statements
console = Console()

def main():
    console.print(Panel.fit("[bold blue]HOUSE PRICE PREDICTION - COMPLETE MACHINE LEARNING PIPELINE[/bold blue]", subtitle="Linear Regression End-to-End Project"))
    
    # Define paths
    raw_data_path = 'dataset/house_price.csv'
    model_path = 'models/linear_regression_model.pkl'
    metrics_path = 'outputs/model_metrics.txt'
    predictions_path = 'outputs/predictions.csv'
    graphs_dir = 'outputs/graphs'
    
    # Ensure directories exist
    os.makedirs('dataset', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)
    
    # ----------------------------------------------------
    # STEP 1: Generate Dataset
    # ----------------------------------------------------
    console.print("\n[bold cyan][Step 1/8] Generating Synthetic Dataset...[/bold cyan]")
    raw_df = generate_house_prices(n_samples=500, random_seed=42)
    raw_df.to_csv(raw_data_path, index=False)
    console.print(f"[green][OK] Raw dataset generated and saved to [underline]{raw_data_path}[/underline]. Shape: {raw_df.shape}[/green]")
    
    # ----------------------------------------------------
    # STEP 2: Preprocess and Clean Data
    # ----------------------------------------------------
    console.print("\n[bold cyan][Step 2/8] Preprocessing and Cleaning Data...[/bold cyan]")
    cleaned_df = preprocess_pipeline(raw_data_path)
    console.print(f"[green][OK] Data preprocessed. Nulls filled, duplicates removed, IQR outliers removed. New Shape: {cleaned_df.shape}[/green]")
    
    # ----------------------------------------------------
    # STEP 3: Exploratory Data Analysis (EDA)
    # ----------------------------------------------------
    console.print("\n[bold cyan][Step 3/8] Running Exploratory Data Analysis (EDA)...[/bold cyan]")
    plot_eda(cleaned_df, output_dir=graphs_dir)
    console.print(f"[green][OK] EDA completed. Graphs saved to [underline]{graphs_dir}/[/underline][/green]")
    
    # ----------------------------------------------------
    # STEP 4: Train-Test Split
    # ----------------------------------------------------
    console.print("\n[bold cyan][Step 4/8] Splitting Data into Train/Test Sets (80/20)...[/bold cyan]")
    X_train, X_test, y_train, y_test = split_data(cleaned_df, target_col='Price', test_size=0.2, random_state=42)
    console.print("[green][OK] Split complete. Features (X) & Target (Y) defined.[/green]")
    
    # ----------------------------------------------------
    # STEP 5: Train Model and Save
    # ----------------------------------------------------
    console.print("\n[bold cyan][Step 5/8] Training Linear Regression Model...[/bold cyan]")
    model = train_linear_regression(X_train, y_train)
    save_model(model, model_path)
    console.print(f"[green][OK] Model successfully trained and saved to [underline]{model_path}[/underline][/green]")
    
    # ----------------------------------------------------
    # STEP 6: Model Prediction & Evaluation
    # ----------------------------------------------------
    console.print("\n[bold cyan][Step 6/8] Evaluating Model on Test Dataset...[/bold cyan]")
    y_pred = predict_batch(model, X_test)
    metrics = calculate_metrics(y_test, y_pred)
    save_metrics_to_file(metrics, metrics_path)
    save_predictions_csv(X_test, y_test, y_pred, predictions_path)
    console.print(f"[green][OK] Evaluations saved to [underline]{metrics_path}[/underline] and predictions saved to [underline]{predictions_path}[/underline][/green]")
    
    # ----------------------------------------------------
    # STEP 7: Visualizing Model Results
    # ----------------------------------------------------
    console.print("\n[bold cyan][Step 7/8] Generating Model Results Visualizations...[/bold cyan]")
    plot_results(y_test, y_pred, X_train.columns, model.coef_, output_dir=graphs_dir)
    console.print(f"[green][OK] Result visualization graphs saved to [underline]{graphs_dir}/[/underline][/green]")
    
    # ----------------------------------------------------
    # STEP 8: Custom Predictions (Demo)
    # ----------------------------------------------------
    console.print("\n[bold cyan][Step 8/8] Generating Predictions for Custom House Scenarios...[/bold cyan]")
    custom_houses = [
        {"name": "House 1 (Standard)", "sqft": 1800, "beds": 3, "baths": 2},
        {"name": "House 2 (Large)", "sqft": 2500, "beds": 4, "baths": 3},
        {"name": "House 3 (Executive)", "sqft": 3200, "beds": 5, "baths": 4}
    ]
    
    # Create a nice rich table for results
    table = Table(title="Custom House Price Predictions", header_style="bold magenta")
    table.add_column("Scenario", style="cyan")
    table.add_column("Square Footage", justify="right")
    table.add_column("Bedrooms", justify="right")
    table.add_column("Bathrooms", justify="right")
    table.add_column("Predicted Price ($)", justify="right", style="bold green")
    
    for h in custom_houses:
        pred_p = predict_price(model, h["sqft"], h["beds"], h["baths"])
        table.add_row(
            h["name"],
            f"{h['sqft']:,} sq ft",
            str(h["beds"]),
            str(h["baths"]),
            f"${pred_p:,.2f}"
        )
        
    console.print(table)
    console.print("\n[bold green][OK] Pipeline completed successfully! Project is fully built and ready.[/bold green]\n")

if __name__ == "__main__":
    main()
