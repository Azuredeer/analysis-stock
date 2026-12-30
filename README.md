# Indonesian Coal Stocks: Analysis, Clustering & Forecasting

Analysis of 7 coal-mining stocks on the Indonesia Stock Exchange (ADRO, BUMI, BYAN, GEMS, INDY, ITMG, PTBA): price behaviour, clustering, risk metrics, and price forecasting with Prophet and LSTM.

## What's inside

| Notebook | What it does |
|---|---|
| `analisis_stock.ipynb` | Exploratory analysis of price and volume across the 7 stocks |
| `testing_model.ipynb` | K-Means vs. hierarchical clustering of trading data (2 clusters; silhouette 0.866, Davies-Bouldin 0.360) |
| `model_prophet_forecasting.ipynb` | Prophet with cross-validation, and a 3-layer LSTM on ADRO closing prices (test MAPE 3.16%) |
| `risk_management.ipynb` | Return distribution, drawdowns, Sharpe ratio and monthly returns against the IHSG (^JKSE) benchmark with QuantStats |
| `deployment_model.ipynb` | Streamlit wrapper that loads the trained LSTM (`lstm_stock_model.h5`) |

## Run

Install dependencies with `pip install -r requirements.txt`, then open the notebooks in Jupyter.

## Stack

Python · Pandas · Prophet · TensorFlow/Keras (LSTM) · Scikit-learn · QuantStats · Plotly · Streamlit
