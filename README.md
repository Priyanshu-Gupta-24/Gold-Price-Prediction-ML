# 🪙 Gold Price Prediction System — Indian Markets

> **Multi-model ML framework for next-day gold price prediction with state-wise INR/10g forecasts across all 34 Indian states and union territories.**

---

## 📌 Overview

This project builds a multi-model ML pipeline (Linear Regression, Random Forest, XGBoost) trained on **10 years of real Indian financial market data** to predict next-day gold prices in **INR per 10 grams**. It performs end-to-end EDA, preprocessing, and feature engineering — lag returns, EMAs, interaction ratios, and volatility measures — producing **25 predictive features** capturing market trends and macroeconomic signals. Random Forest and XGBoost achieve test R² of **99.21%** and **99.24%** respectively on a strict chronological holdout, via GridSearchCV tuning. A hybrid recursive forecasting system (RF + XGBoost, 50/50) generates **10/30/90-day price projections** across all 34 Indian states and UTs with GST and regional factor adjustments. SHAP explainability is applied to both tree models, identifying the dominant drivers of gold return predictions in the Indian market.

### Key Contributions

| # | Contribution |
|---|---|
| 1 | **Real 10-year dataset** (April 2016 – April 2026) from 5 Yahoo Finance tickers |
| 2 | **25 engineered features** — EMAs, lag returns, USD/INR, crude oil, equity indices |
| 3 | **Leakage fix** — previous-day price reconstruction base for tree models |
| 4 | **Dual-target design** — price target for LR, return target for RF/XGBoost |
| 5 | **50/50 Hybrid recursive forecast** — RF + XGBoost, 10/30/90-day horizons |
| 6 | **SHAP explainability** for both RF and XGBoost |
| 7 | **State-wise prices** for all 34 Indian states & UTs with 3% GST applied |

---

## 📊 Model Performance

| Model | R² Train | R² Test | RMSE (₹) | MAE (₹) | MAPE | Overfit Gap |
|---|---|---|---|---|---|---|
| Linear Regression *(baseline)* | 0.9979 | 0.9875 | 2,991.69 | 1,899.64 | 1.78% | 0.0104 |
| Random Forest ⭐ | 0.9971 | 0.9921 | 2,376.09 | 1,468.58 | 1.45% | 0.0050 |
| **XGBoost ⭐** | **0.9970** | **0.9924** | **2,334.19** | **1,433.53** | **1.43%** | **0.0046** |

> All metrics computed on a strict **chronological 80/20 holdout** (no data shuffling). RMSE and MAE are in ₹/10g.

---

## 🗂️ Project Structure

```
gold-price-prediction/
│
├── Gold_Price_Prediction.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## 🔧 Notebook Structure

| Section | Description |
|---|---|
| **1** | Install & Import |
| **2** | Data Extraction — 5 Yahoo Finance tickers, USD→INR conversion |
| **3** | Preprocessing — feature engineering, dual targets, leakage-safe split |
| **4** | EDA — price history, correlation heatmap |
| **5** | Linear Regression (Ridge) — baseline |
| **6** | Random Forest — GridSearchCV on stationary returns |
| **7** | XGBoost — GridSearchCV + regularisation |
| **8** | SHAP Deep-Dive — bar, beeswarm, waterfall for RF & XGBoost |
| **9** | Model Comparison — 7-panel dashboard |
| **10** | Hybrid Recursive Forecast — RF+XGB 50/50, 10/30/90-day |
| **11** | State-wise Prices — all 34 Indian states & UTs |
| **12** | Final Summary |

---

## 📈 Data Sources

| Ticker | Instrument | Role |
|---|---|---|
| `GC=F` | Gold Futures (USD/oz → INR/10g) | **Target variable** |
| `USDINR=X` | USD/INR Exchange Rate | Feature + INR conversion |
| `CL=F` | Crude Oil Futures (USD → INR/bbl) | Macroeconomic feature |
| `^NSEI` | Nifty 50 Index | Indian equity feature |
| `^BSESN` | BSE Sensex Index | Indian equity feature |

**Period:** 15 April 2016 → 15 April 2026 · **~2,500 daily observations**

---

## ⚙️ Feature Engineering (25 Features)

| Feature Group | Features | Purpose |
|---|---|---|
| **Returns** | `Gold_Return`, `USD_Return`, `Crude_Return`, `Nifty_Return`, `Sensex_Return` | Daily % changes |
| **Momentum Lags** | `Lag_1` through `Lag_9` | Autoregressive memory |
| **Trend** | `EMA_20`, `EMA_50`, `EMA_Ratio` | Short/medium-term trend & crossover |
| **Volatility** | `Volatility` (7d), `Gold_Vol_20` (20d), `USD_Vol` (7d) | Market turbulence |
| **Macro Ratio** | `Gold_Crude` | Relative commodity valuation |

---

## 🔬 Methodology Highlights

### Dual-Target Design
- **Linear Regression** → predicts next-day **price** directly (can extrapolate)
- **RF / XGBoost** → predict next-day **return** (tree models cannot extrapolate beyond training price range)

### Hybrid Forecast Algorithm
```
For each step in forecast horizon:
  1. RF  predicts next-day return  → clipped to ±5%
  2. XGB predicts next-day return  → clipped to ±5%
  3. Blend: hybrid_return = 0.5 × RF + 0.5 × XGB
  4. Volatility-adaptive clip: ±1.5% (calm) to ±4% (volatile)
  5. price = prev_price × (1 + hybrid_return)
  6. Append to history → recompute features → repeat
```

### State-wise Price Formula
```
State_Price = Gold_INR_10g × (1 + 0.03 GST) × (1 + State_Factor)
```
State factors range from **−0.5% (Goa, Puducherry)** to **+2.0% (Mizoram, Nagaland, Ladakh)**

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/Priyanshu-Gupta-24/Gold-Price-Prediction-ML.git
cd Gold-Price-Prediction-ML
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the notebook
```bash
jupyter notebook Gold_Price_Prediction.ipynb
```

> **Note:** The notebook downloads live market data via `yfinance` on each run. Results may vary slightly depending on the execution date you decide to use.

---

## 👤 Author

**Priyanshu Gupta** · BT23CSE187  
Department of Computer Science and Engineering  
Indian Institute of Information Technology, Nagpur  

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
