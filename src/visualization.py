"""
visualization.py

This module contains functions to generate and save professional-grade plots using Matplotlib and Seaborn.
It provides functions for Exploratory Data Analysis (EDA) visualizations as well as
evaluating model results (e.g., actual vs. predicted prices, residual analysis).
"""

import os
import matplotlib
# Use the 'Agg' backend to prevent matplotlib from opening GUI windows during automated scripts
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Apply a premium and clean visual style
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16,
    'figure.figsize': (10, 6),
    'font.family': 'sans-serif'
})

# Custom premium palette
COLOR_PRIMARY = '#1f77b4'  # Professional Steel Blue
COLOR_SECONDARY = '#aec7e8'
COLOR_ACCENT = '#ff7f0e'     # Warm Orange
COLOR_MUTED = '#7f7f7f'

def plot_eda(df, output_dir='outputs/graphs'):
    """
    Generates and saves the exploratory data analysis plots.
    """
    os.makedirs(output_dir, exist_ok=True)
    print("--- GENERATING EDA VISUALIZATIONS ---")
    
    # 1. Histogram: Distribution of House Prices
    plt.figure()
    sns.histplot(df['Price'], kde=True, color=COLOR_PRIMARY, bins=25)
    plt.title('Distribution of House Prices')
    plt.xlabel('Price ($)')
    plt.ylabel('Count')
    plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
    plt.tight_layout()
    path_hist = os.path.join(output_dir, 'histogram_price.png')
    plt.savefig(path_hist, dpi=150)
    plt.close()
    print(f"[INFO] Saved price distribution histogram to {path_hist}")
    
    # 2. Count Plot: Distribution of Bedrooms
    plt.figure()
    sns.countplot(data=df, x='Bedrooms', hue='Bedrooms', palette='Blues', legend=False)
    plt.title('Distribution of House Bedrooms')
    plt.xlabel('Number of Bedrooms')
    plt.ylabel('Count')
    plt.tight_layout()
    path_count = os.path.join(output_dir, 'countplot_bedrooms.png')
    plt.savefig(path_count, dpi=150)
    plt.close()
    print(f"[INFO] Saved bedrooms count plot to {path_count}")
    
    # 3. Box Plot: Price by Bedroom Count
    plt.figure()
    sns.boxplot(data=df, x='Bedrooms', y='Price', hue='Bedrooms', palette='coolwarm', legend=False)
    plt.title('House Prices by Number of Bedrooms')
    plt.xlabel('Bedrooms')
    plt.ylabel('Price ($)')
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, loc: "{:,}".format(int(y))))
    plt.tight_layout()
    path_box = os.path.join(output_dir, 'boxplot_price_by_bedrooms.png')
    plt.savefig(path_box, dpi=150)
    plt.close()
    print(f"[INFO] Saved price-by-bedrooms box plot to {path_box}")
    
    # 4. Scatter Plot: Square Footage vs Price
    plt.figure()
    sns.scatterplot(data=df, x='Square_Footage', y='Price', alpha=0.7, color=COLOR_PRIMARY, edgecolor='w')
    plt.title('House Price vs. Square Footage')
    plt.xlabel('Square Footage (sq ft)')
    plt.ylabel('Price ($)')
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, loc: "{:,}".format(int(y))))
    plt.tight_layout()
    path_scatter = os.path.join(output_dir, 'scatterplot_sqft_vs_price.png')
    plt.savefig(path_scatter, dpi=150)
    plt.close()
    print(f"[INFO] Saved square footage scatter plot to {path_scatter}")
    
    # 5. Regression Plot: Square Footage vs Price
    plt.figure()
    sns.regplot(data=df, x='Square_Footage', y='Price', color=COLOR_PRIMARY, scatter_kws={'alpha': 0.5}, line_kws={'color': COLOR_ACCENT})
    plt.title('Regression Fit: House Price vs. Square Footage')
    plt.xlabel('Square Footage (sq ft)')
    plt.ylabel('Price ($)')
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, loc: "{:,}".format(int(y))))
    plt.tight_layout()
    path_reg = os.path.join(output_dir, 'regressionplot_sqft_vs_price.png')
    plt.savefig(path_reg, dpi=150)
    plt.close()
    print(f"[INFO] Saved regression plot to {path_reg}")

    # 6. Pair Plot: Relationships across all features
    # Since pairplot uses subplots and takes some time, we will run it on clean columns
    pair_grid = sns.pairplot(df, diag_kind='kde', plot_kws={'alpha':0.6, 'color':COLOR_PRIMARY})
    pair_grid.fig.suptitle('Pairwise Relationship Plot of House Dataset', y=1.02)
    path_pair = os.path.join(output_dir, 'pairplot_all_features.png')
    pair_grid.savefig(path_pair, dpi=150)
    plt.close()
    print(f"[INFO] Saved pairwise pair plot to {path_pair}")
    
    # 7. Correlation Heatmap
    plt.figure(figsize=(8, 6))
    corr_matrix = df.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', fmt='.2f', vmin=-1, vmax=1, linewidths=0.5)
    plt.title('Correlation Matrix Heatmap')
    plt.tight_layout()
    path_corr = os.path.join(output_dir, 'correlation_heatmap.png')
    plt.savefig(path_corr, dpi=150)
    plt.close()
    print(f"[INFO] Saved correlation matrix heatmap to {path_corr}")
    
    # 8. Distribution Plot (KDE Plot for target variable)
    plt.figure()
    sns.kdeplot(data=df, x='Price', fill=True, color=COLOR_PRIMARY, alpha=0.5)
    plt.title('Probability Density (KDE) of House Prices')
    plt.xlabel('Price ($)')
    plt.ylabel('Density')
    plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
    plt.tight_layout()
    path_kde = os.path.join(output_dir, 'distribution_price_kde.png')
    plt.savefig(path_kde, dpi=150)
    plt.close()
    print(f"[INFO] Saved KDE distribution plot to {path_kde}")
    
    print("--- EDA VISUALIZATIONS COMPLETE ---\n")

def plot_results(y_true, y_pred, feature_names, coefficients, output_dir='outputs/graphs'):
    """
    Generates and saves visualizations of the model results.
    """
    os.makedirs(output_dir, exist_ok=True)
    print("--- GENERATING MODEL RESULTS VISUALIZATIONS ---")
    
    residuals = y_true - y_pred
    
    # 1. Actual vs Predicted Scatter Plot
    plt.figure()
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.7, color=COLOR_PRIMARY, edgecolor='w')
    # Ideal y=x diagonal line
    max_val = max(y_true.max(), y_pred.max())
    min_val = min(y_true.min(), y_pred.min())
    plt.plot([min_val, max_val], [min_val, max_val], color=COLOR_ACCENT, linestyle='--', lw=2, label='Perfect Prediction (y=x)')
    plt.title('Actual vs. Predicted House Prices')
    plt.xlabel('Actual Price ($)')
    plt.ylabel('Predicted Price ($)')
    plt.legend()
    plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, loc: "{:,}".format(int(y))))
    plt.tight_layout()
    path_act_vs_pred = os.path.join(output_dir, 'actual_vs_predicted.png')
    plt.savefig(path_act_vs_pred, dpi=150)
    plt.close()
    print(f"[INFO] Saved Actual vs. Predicted plot to {path_act_vs_pred}")
    
    # 2. Residual Plot (Residuals vs Predicted Prices)
    plt.figure()
    sns.scatterplot(x=y_pred, y=residuals, alpha=0.7, color=COLOR_PRIMARY, edgecolor='w')
    plt.axhline(0, color=COLOR_ACCENT, linestyle='--', lw=2)
    plt.title('Residuals vs. Predicted Values (Homoscedasticity Check)')
    plt.xlabel('Predicted Price ($)')
    plt.ylabel('Residual (Actual - Predicted) ($)')
    plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, loc: "{:,}".format(int(y))))
    plt.tight_layout()
    path_residuals = os.path.join(output_dir, 'residual_plot.png')
    plt.savefig(path_residuals, dpi=150)
    plt.close()
    print(f"[INFO] Saved Residual plot to {path_residuals}")
    
    # 3. Residual Distribution
    plt.figure()
    sns.histplot(residuals, kde=True, color=COLOR_PRIMARY, bins=20)
    plt.title('Distribution of Residuals (Normality Check)')
    plt.xlabel('Residual (Actual - Predicted) ($)')
    plt.ylabel('Count')
    plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
    plt.tight_layout()
    path_res_dist = os.path.join(output_dir, 'residual_distribution.png')
    plt.savefig(path_res_dist, dpi=150)
    plt.close()
    print(f"[INFO] Saved Residual Distribution plot to {path_res_dist}")
    
    # 4. Feature Importance Plot (Coefficients)
    plt.figure()
    coef_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coefficients
    }).sort_values(by='Coefficient', ascending=False)
    
    sns.barplot(data=coef_df, x='Coefficient', y='Feature', hue='Feature', palette='viridis', legend=False)
    plt.title('Model Coefficients (Feature Weights)')
    plt.xlabel('Coefficient Value ($ impact per unit increase)')
    plt.ylabel('Feature')
    plt.tight_layout()
    path_coef = os.path.join(output_dir, 'feature_importance_coefficients.png')
    plt.savefig(path_coef, dpi=150)
    plt.close()
    print(f"[INFO] Saved Feature Importance plot to {path_coef}")
    
    print("--- MODEL RESULTS VISUALIZATIONS COMPLETE ---\n")
