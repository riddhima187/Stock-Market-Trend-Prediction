# 📈 Stock Market Trend Prediction Using Hybrid Machine Learning

A sophisticated end-to-end machine learning system for predicting NIFTY 50 market trends using a **hybrid ensemble of LSTM, XGBoost, and NLP-based sentiment analysis**. The model classifies next-day market movement into three classes: **UP**, **DOWN**, or **SIDEWAYS**.

---

## 🏆 Highlights

- **Hybrid Architecture** — Combines deep learning (LSTM), tree-based models (XGBoost, Random Forest, Gradient Boosting), and transformer-based NLP sentiment into a meta-learner ensemble
- **Rich Feature Engineering** — 20+ technical indicators including RSI, MACD, Bollinger Bands, ATR, OBV, VWAP, and Stochastic Oscillator
- **Global Market Signals** — Integrates India VIX, USD/INR exchange rate, and Crude Oil prices
- **Class Imbalance Handling** — Uses SMOTE oversampling to balance UP/DOWN/SIDEWAYS classes
- **Explainability** — SHAP values for model interpretability
- **Live Data** — Downloads historical NIFTY 50 data via `yfinance` (2018–2026)

---

## 🏗️ Architecture

```
                        ┌─────────────────────┐
                        │   NIFTY 50 + Global  │
                        │   Market Data         │
                        └────────┬────────────┘
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                   ▼
       ┌─────────┐        ┌──────────┐       ┌────────────┐
       │  LSTM   │        │ XGBoost/ │       │ Transformer│
       │ (Seq.)  │        │ RF / GBM │       │  Sentiment │
       └────┬────┘        └────┬─────┘       └─────┬──────┘
            │                  │                    │
            └──────────────────┼────────────────────┘
                               ▼
                     ┌──────────────────┐
                     │  Meta-Learner    │
                     │ (Logistic Reg.)  │
                     └────────┬─────────┘
                              ▼
                   UP  /  SIDEWAYS  /  DOWN
```

---

## 🛠️ Tech Stack

| Category | Libraries |
|---|---|
| Data | `yfinance`, `pandas`, `numpy` |
| Technical Analysis | `ta` (trend, momentum, volatility, volume) |
| Deep Learning | `tensorflow`, `keras` (LSTM, BatchNorm, Dropout) |
| ML Models | `xgboost`, `scikit-learn` (RF, GBM, Logistic Regression) |
| NLP / Sentiment | `transformers`, `torch` |
| Imbalance | `imbalanced-learn` (SMOTE) |
| Explainability | `shap` |
| Visualization | `matplotlib`, `seaborn` |

---

## 📦 Installation

```bash
pip install numpy pandas yfinance ta xgboost shap imbalanced-learn \
            transformers torch scikit-learn tensorflow matplotlib seaborn
```

> ⚠️ Recommended: Use a dedicated conda environment for dependency compatibility.
> 
> ```bash
> conda create -n hybridnet python=3.10
> conda activate hybridnet
> ```

---

## ⚙️ Configuration

All key parameters are defined in the **CONFIG block** at the top of the notebook:

```python
TICKER       = '^NSEI'          # NIFTY 50 index
START_DATE   = '2018-01-01'
END_DATE     = '2026-04-22'
SIDEWAYS_THR = 0.003            # ±0.3% threshold for sideways classification
LOOKBACK     = 30               # Sequence length for LSTM
TEST_SPLIT   = 0.15             # 85% train / 15% test
LSTM_EPOCHS  = 80
LSTM_BATCH   = 32
```

---

## 🔄 Pipeline Steps

| Step | Description |
|---|---|
| **1** | Dependency check and import |
| **2** | Download NIFTY 50 + global signals (VIX, USD/INR, Crude Oil) |
| **3** | Feature engineering — 20+ technical indicators |
| **4** | Label generation (UP / SIDEWAYS / DOWN) + class distribution |
| **5** | Train/test split, StandardScaler normalization, SMOTE resampling |
| **6a** | LSTM model training on sequential features |
| **6b** | XGBoost / Random Forest / Gradient Boosting training |
| **7** | Meta-learner stacking ensemble |
| **8** | SHAP explainability analysis |
| **9** | Final evaluation and visualizations |

---

## 📁 Project Structure

```
Stock_Market_Trend_Prediction/
│
├── Hybrid_Ml_Model.ipynb    # Main notebook
└── README.md
```

---

## 📊 Model Evaluation

The hybrid model is evaluated on:
- **Accuracy Score**
- **F1 Score** (macro-averaged across 3 classes)
- **Matthews Correlation Coefficient (MCC)**
- **Classification Report** (per-class precision, recall, F1)
- **Confusion Matrix**

---

## 📌 Notes

- This project is for **educational and research purposes only** and should **not** be used as financial advice
- Results depend heavily on market regime; past performance does not guarantee future results
- The NLP sentiment module uses a pre-trained HuggingFace transformer model

---

## 🙋 Author

Built as an advanced ML research project combining time-series deep learning, ensemble methods, and NLP sentiment for financial market prediction.

Riddhima Sharma ( 2nd Year 4th Sem )
