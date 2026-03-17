# Oil & Energy Sector Stock Price Analysis and Prediction using LSTM

## Overview
This project performs a comprehensive financial analysis of seven major oil and energy
companies using historical stock market data fetched from Yahoo Finance. It covers
exploratory data analysis, correlation studies, risk assessment, and stock price
prediction using a Long Short-Term Memory (LSTM) deep learning model.

---

## Companies Analyzed

| Ticker | Company                          |
|--------|----------------------------------|
| OXY    | Occidental Petroleum Corporation |
| XOM    | Exxon Mobil Corporation          |
| SHEL   | Shell plc                        |
| MPC    | Marathon Petroleum Corporation   |
| IMO    | Imperial Oil Limited             |
| SU     | Suncor Energy Inc.               |
| LBRT   | Liberty Energy Inc.              |

---

## Objective
- Fetch and process one year of historical stock data for 7 energy companies
- Perform exploratory data analysis on closing prices and trading volume
- Compute moving averages (10, 20, 50 days) for trend identification
- Analyze and visualize daily returns and their distributions
- Study inter-stock correlations using heatmaps and pair plots
- Assess risk vs. expected return for each company
- Build and train an LSTM neural network to predict future closing prices
- Evaluate model performance using Root Mean Squared Error (RMSE)

---

## Dataset
- **Source:** Yahoo Finance via `yfinance` and `pandas_datareader`
- **Time Period:** September 7, 2022 to present date of execution
- **Data Fields:** Open, High, Low, Close, Adjusted Close, Volume
- **Output File:** `StockPriceData.csv`

---

## Methodology

### 1. Data Collection
- Download historical OHLCV data for all 7 tickers using `yfinance`
- Assign company names to each individual DataFrame
- Concatenate all stocks into one consolidated DataFrame
- Export to `StockPriceData.csv` for reference

### 2. Exploratory Data Analysis
- Generate descriptive statistics for each stock using `.describe()`
- Plot historical adjusted closing prices for all 7 companies
- Plot daily trading volume over the full time period

### 3. Moving Average Analysis
- Calculate 10-day, 20-day, and 50-day moving averages
- Overlay moving averages on adjusted closing price charts
- Identify short-term and long-term price trends per company

### 4. Daily Return Analysis
- Compute daily percentage change in adjusted closing price
- Visualize daily returns as line charts with markers
- Plot return distributions as histograms (50 bins) per company

### 5. Correlation Analysis
- Fetch closing prices using `pandas_datareader` for all tickers
- Generate PairGrid visualizations:
  - Upper triangle: scatter plots
  - Lower triangle: KDE plots
  - Diagonal: histograms
- Plot correlation heatmaps for both daily returns and closing prices

### 6. Risk vs. Return Assessment
- Scatter plot of mean daily return (expected return) vs. standard
  deviation (risk) for all 7 companies
- Annotate each point with the stock ticker for easy comparison

### 7. LSTM Price Prediction
- Extract closing price column for each stock individually
- Normalize data using MinMaxScaler (range 0 to 1)
- Split data sequentially: 95% training, 5% testing
- Data is split sequentially (time-based) to prevent data leakage
  and preserve temporal order — no shuffling applied
- Create 60-day lookback sequences for model input
- Train a separate LSTM model for each of the 7 stocks
- Generate predictions on the test set
- Inverse transform predictions back to USD scale
- Calculate RMSE for each stock
- Visualize training data, actual prices, and predicted prices

---

## Model Architecture
```
Input — 60-day closing price sequence
            ↓
LSTM Layer 1 — 128 units (return_sequences=True)
            ↓
LSTM Layer 2 — 64 units (return_sequences=False)
            ↓
Dense Layer  — 25 units
            ↓
Dense Layer  — 1 unit (predicted closing price)

Optimizer  : Adam
Loss       : Mean Squared Error (MSE)
Epochs     : 20–50 (tunable)
Batch Size : 1
```

---

## Results

| Ticker | Company                          | RMSE                          |
|--------|----------------------------------|-------------------------------|
| OXY    | Occidental Petroleum Corporation | 
| XOM    | Exxon Mobil Corporation          | 
| SHEL   | Shell plc                        | 
| MPC    | Marathon Petroleum Corporation   | 
| IMO    | Imperial Oil Limited             | 
| SU     | Suncor Energy Inc.               | 
| LBRT   | Liberty Energy Inc.              |


---

## Key Findings
- Moving averages reveal clear trend cycles across energy stocks,
  with periods of heightened volatility throughout the analysis period
- Daily returns show variability and volatility clustering, consistent
  with financial time series behavior
- Correlation analysis indicates strong relationships among major US
  oil companies, particularly between OXY and XOM
- Risk-return analysis highlights LBRT as relatively higher risk
  compared to its peers in this portfolio
- The LSTM model captures general price trends, though predictive
  accuracy varies across stocks

---

## Tech Stack
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- yfinance
- pandas_datareader
- Scikit-learn (MinMaxScaler)
- Keras / TensorFlow (LSTM)

---

## How to Run

Install all dependencies:
```bash
pip install pandas numpy matplotlib seaborn yfinance pandas_datareader scikit-learn tensorflow keras
```

Run the notebook:
```bash
jupyter notebook stock_price_prediction.ipynb
```

---

## Output Files
```
StockPriceData.csv    <- consolidated OHLCV data for all 7 companies
```


## Conclusion
This project delivers a complete end-to-end data science pipeline for energy
sector stock analysis — from live data collection and exploratory analysis
through deep learning-based price prediction. The LSTM model provides a
baseline for capturing general closing price trends across all seven companies,
with clear opportunities to improve accuracy through extended training,
hyperparameter tuning, and richer feature engineering.
