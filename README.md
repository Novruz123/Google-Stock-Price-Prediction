# Time Series with Facebook Prophet

This project focuses on forecasting Google's closing stock prices using **Facebook Prophet** and tuning the model's hyperparameters with **Bayesian Optimization (Optuna)**. The final model predicts stock closing prices for the next **100 business days**.

## Project Overview
* **Goal:** Predict Google (`GOOG`) closing stock prices for the next 100 trading days.
* **Script Name:** `Google Stock Price Prediction`
* **Note on Dataset:** Although the case study description mentions 2013–2018, the provided `GOOGLE.csv` dataset covers historical stock data from **2004 to 2022**. The full date range was used for analysis, training, and forecasting.

## Workflow & Methodology
1. **Data Cleaning & Preparation:** Converted the `Date` column to `datetime`, sorted records chronologically, reset the index, and checked for missing and duplicate values.
2. **Exploratory Data Analysis (EDA):** Visualized closing prices over time, identifying an exponential upward trend, rising volatility after 2018, and sharp market shocks (2008 financial crisis, 2020 COVID-19 dip).
3. **Time Series Analysis:**
   * **Seasonal Decomposition (`multiplicative`):** Evaluated weekly (`period=5`), monthly (`period=21`), and yearly (`period=252` trading days) cycles. Yearly seasonality showed the clearest pattern (±5% impact).
   * **Autocorrelation (ACF & PACF):** Analyzed `lags=50` to confirm strong non-stationarity/trend in ACF and direct lag-1 dependence in PACF.
4. **Train/Test Split:** Formatted data into Prophet's required `ds` and `y` columns, keeping the last **100 trading days** as the test set without shuffling.
5. **Baseline Model:** Trained a default Prophet model to establish a benchmark MAE.
6. **Hyperparameter Tuning (Bayesian Optimization):** Used **Optuna** to optimize `changepoint_prior_scale`, `seasonality_prior_scale`, and `seasonality_mode`, minimizing Mean Absolute Error (MAE).
7. **Final Forecast:** Retrained the optimized model on the full dataset and generated a 100-business-day forecast (`freq='B'`).

## Results

| Model | MAE (USD) | Notes |
| :--- | :---: | :--- |
| **Baseline Prophet** | `422.27` | Default parameters (underfit the 2020–2021 surge) |
| **Optimized Prophet (Optuna)** | **`397.60`** | Improved by ~$24.67 |

### Best Hyperparameters Found
* `changepoint_prior_scale`: `0.4101`
* `seasonality_prior_scale`: `0.0110`
* `seasonality_mode`: `'additive'`

## Tech Stack
* Python
* Pandas, Matplotlib
* Statsmodels (`seasonal_decompose`, `plot_acf`, `plot_pacf`)
* Prophet (Facebook Prophet)
* Optuna (Bayesian Optimization)
* Scikit-learn (`mean_absolute_error`)

## How to Run
```bash
git clone [https://github.com/](https://github.com/)<your-username>/Time-Series-with-Facebook-Prophet.git
cd Time-Series-with-Facebook-Prophet
pip install pandas matplotlib statsmodels prophet optuna scikit-learn
