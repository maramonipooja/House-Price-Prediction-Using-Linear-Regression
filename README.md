# House Price Prediction Using Linear Regression

[![Python Version](https://img.shields.io/badge/python-3.8%20%7C%203.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-v1.0%2B-orange.svg)](https://scikit-learn.org/)
[![Visualizations](https://img.shields.io/badge/visualizations-Matplotlib%20%7C%20Seaborn-green.svg)](https://seaborn.pydata.org/)

An end-to-end, modular, and production-ready Machine Learning project that predicts the selling price of a house based on physical features using **Multiple Linear Regression**. 

Designed for students, beginners, developers, and portfolios, this repository demonstrates complete data-engineering, model training, performance analysis, and interactive terminal inference.

---

## 🚀 Key Features

* **Modular Architecture:** Pure Python package design separating preprocessing, training, visual plotting, evaluation, and user prediction logic.
* **Realistic Preprocessing:** Clean real-world anomalies: imputes missing data (median approach), drops duplicates, and handles mathematical outliers using the IQR technique.
* **Automated Orchestration:** Single-command execution via `main.py` to trigger the entire pipeline from scratch.
* **Interactive CLI Tool:** Enter square footage, bedrooms, and bathrooms in the console to predict selling prices instantly.
* **Interactive Jupyter Notebook:** Complete exploratory workspace with markdown descriptions, inline plots, equations, and code blocks for educational walk-throughs.
* **Academic Project Report:** Standard 17-section report ready for university submissions or portfolios.

---

## 📊 Dataset Overview

The project uses a structured dataset with the following parameters:

| Column Name | Data Type | Role | Feature Description |
| :--- | :--- | :--- | :--- |
| `Square_Footage` | Float / Numeric | Independent Variable ($x_1$) | Total indoor living area (sq ft) |
| `Bedrooms` | Integer | Independent Variable ($x_2$) | Count of bedrooms |
| `Bathrooms` | Float | Independent Variable ($x_3$) | Count of bathrooms (supports half baths) |
| `Price` | Float / Numeric | Dependent Target ($y$) | House selling price in USD ($) |

*To demonstrate data engineering skills, the raw CSV is injected with 10 nulls, 5 duplicate entries, and 5 severe outliers. All are systematically resolved during preprocessing.*

---

## 🛠️ Technologies Used

* **Pandas:** Tabular data structure creation, manipulation, and analysis.
* **NumPy:** Mathematical computations and multi-dimensional arrays.
* **Matplotlib & Seaborn:** High-fidelity scatter, box, distribution, pair, and correlation plots.
* **Scikit-Learn:** Model fitting, evaluation metrics, and train-test splits.
* **Joblib:** Serializing and exporting the trained model parameters (`.pkl`).
* **Rich:** Creating gorgeous terminal outputs, prompts, panels, and tables.

---

## 🤖 The Machine Learning Algorithm

We implement a **Multiple Linear Regression** model. It fits a linear relationship between the input features and the house price by minimizing the sum of squared errors (residuals) using **Ordinary Least Squares (OLS)**:

$$y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_3 x_3 + \epsilon$$

### Why Linear Regression?
* **High Interpretability:** You know exactly how much each variable contributes to the final price.
* **Computational Efficiency:** Incredibly fast training and execution.
* **Baseline Benchmark:** Serves as the industry-standard starting model.

---

## 📂 Project Structure

```
House-Price-Prediction/
│
├── dataset/
│   └── house_price.csv                 # Raw dataset (generated with noise/anomalies)
│
├── notebooks/
│   └── HousePricePrediction.ipynb      # Step-by-step interactive Jupyter notebook
│
├── src/
│   ├── __init__.py                     # Package declaration
│   ├── generate_dataset.py             # Generates raw CSV data
│   ├── data_preprocessing.py           # Handles missing values, duplicates, and outliers
│   ├── train_model.py                  # Trains and exports regression model
│   ├── evaluation.py                   # Computes MAE, MSE, RMSE, R² scores
│   ├── visualization.py                # Exports matplotlib/seaborn plots
│   └── prediction.py                   # General inference & batch prediction logic
│
├── models/
│   └── linear_regression_model.pkl      # Saved Joblib model binaries
│
├── outputs/
│   ├── graphs/                         # Folder containing diagnostic plots
│   ├── predictions.csv                 # Outputs test set vs prediction comparisons
│   └── model_metrics.txt               # Documented scores and coefficient descriptions
│
├── README.md                           # Readme overview
├── requirements.txt                    # Project dependencies
├── main.py                             # Runs the entire ML pipeline
├── predict_cli.py                      # Interactive CLI terminal predictor
├── Final_Project_Report.md             # 17-section university-style report
└── LICENSE                             # Open source MIT License
```

---

## 📥 Installation

1. **Clone or Download the Repository:**
   ```bash
   git clone https://github.com/your-username/House-Price-Prediction.git
   cd House-Price-Prediction
   ```

2. **Install Dependencies:**
   Ensure you have Python 3.8+ installed. Run:
   ```bash
   pip install -r requirements.txt
   ```

---

## ⚙️ Usage Instructions

### 1. Run the Entire Machine Learning Pipeline
Execute the orchestrator script to generate data, clean it, train the model, save metrics, and output performance plots:
```bash
python main.py
```

### 2. Launch the Interactive CLI Predictor
Enter custom values for any house size, bedrooms, and bathrooms to get an estimate:
```bash
python predict_cli.py
```

### 3. Launch the Interactive Streamlit Web Application
Run the command below to start a premium visual prediction dashboard in your browser:
```bash
streamlit run app.py
```

### 4. Open the Jupyter Notebook
Explore the interactive development notebook visually:
```bash
jupyter notebook notebooks/HousePricePrediction.ipynb
```

---

## 📈 Sample Outputs

### Model Coefficients Learned:
* **Base Value (Intercept):** ~ \$53,000
* **Per Sq Ft Impact:** ~ \$124.50
* **Per Bedroom Impact:** ~ \$21,200.00
* **Per Bathroom Impact:** ~ \$28,800.00

### Evaluation Summary (`outputs/model_metrics.txt`):
* **Mean Absolute Error (MAE):** ~ \$12,000 (Average prediction error)
* **Root Mean Squared Error (RMSE):** ~ \$15,000 (Standard deviation of errors)
* **Coefficient of Determination ($R^2$):** ~ 98.5% (Variance explained by features)

### Sample Interactive CLI Session:
```text
 ┌──────────────────────────────────────────────────────────┐
 │ House Specifications Entered:                            │
 │   - Square Footage : 2,500.00 sq ft                      │
 │   - Bedrooms       : 4                                   │
 │   - Bathrooms      : 3.0                                 │
 │                                                          │
 │ Estimated Selling Price: $535,650.00                     │
 └──────────────────────────────────────────────────────────┘
```

---

## 🔮 Future Improvements

1. **Geographic Mapping:** Add zip codes or distance metrics to cities to model location factors.
2. **Non-linear Estimators:** Try Random Forests, Gradient Boosted Decision Trees (XGBoost), or Support Vector Regression.
3. **Web-App Deployment:** Deploy a visual dashboard using Streamlit, Flask, or FastAPI.
4. **Regularization:** Introduce Ridge/Lasso to prevent overfitting on higher-dimensional features.

---

## 📝 License

Distributed under the MIT License. See [LICENSE](file:///c:/Users/maram/OneDrive/Documents/Desktop/House%20Price%20Prediction%20Using%20Linear%20Regression/LICENSE) for more information.

---

## 📧 Author Information

* **Name:** Student Name / Developer Name  
* **GitHub:** [your-github-username](https://github.com/your-username)  
* **Email:** email@example.com  

---

## 🤝 Acknowledgements

* [Scikit-Learn documentation](https://scikit-learn.org/stable/)
* [Seaborn Visualization guidelines](https://seaborn.pydata.org/)
* Internship platforms (SkillCraft, Oasis Infobyte, CodSoft, Bharat Intern, etc.) for problem inspiration.
