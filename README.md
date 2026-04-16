# 🛒 Store-Item Sales Forecasting

Predict 3 months of sales (Jan–Mar 2018) for **50 items × 10 stores = 500 combinations**
using 5 years of historical data (2013–2017).

---

## 📁 Project Structure

```
store_sales_project/
├── app.py              ← Streamlit dashboard (run this)
├── model.py            ← Feature engineering + model pipeline
├── lgbm_model.pkl      ← Pre-trained LightGBM model
├── predictions.csv     ← 45,000 forecasted rows (Jan–Mar 2018)
├── train.csv           ← Training data (copy here)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Copy your data files into this folder
cp /path/to/train.csv .
cp /path/to/test.csv  .

# 3. Launch dashboard
streamlit run app.py
```

---

## 📊 Dashboard Features (12 visualizations)

| Chart | Description |
|---|---|
| Main Forecast | Historical + 3-month forecast with confidence band |
| Monthly Seasonality | Avg sales per month (summer peaks visible) |
| Day-of-Week | Weekday vs weekend demand pattern |
| Year-over-Year | 5-year growth trend by month |
| Store × Month Heatmap | Which stores peak in which months |
| Top 10 Items | Highest-selling items bar chart |
| Store Comparison | Annual sales per store (grouped bar) |
| All-Store Forecast | Selected item forecast across all 10 stores |
| Sales Distribution | Box plots per store for selected item |
| Feature Importance | Top 15 LightGBM predictors |
| Forecast Table | Day-by-day predictions for selected store+item |
| Store × Item Heatmap | Full 500-combination forecast overview |

---

## 🤖 Model Details

| Property | Value |
|---|---|
| Algorithm | LightGBM (Gradient Boosting) |
| Trees | 300 |
| Features | 38 |
| Validation MAE | 5.92 |
| Validation RMSE | 7.67 |
| Validation SMAPE | 12.49% |

### Key Features Used
- **Lag features**: 7, 14, 21, 28, 91, 182, 364, 365 days back
- **Rolling stats**: 7/14/30/60/90-day mean & std
- **Calendar**: year, month, day, DOW, DOY, week, quarter, weekend flags
- **Cyclical**: sine/cosine encoding of month, DOW, DOY
- **Store/item means**: global average sales per store and item
- **Trend**: days elapsed since 2013-01-01

---

## 📈 Dataset

| Property | Value |
|---|---|
| Training rows | 913,000 |
| Test rows | 45,000 |
| Stores | 10 |
| Items | 50 |
| Date range | 2013-01-01 → 2017-12-31 |
| Forecast period | 2018-01-01 → 2018-03-31 |
| Target | `sales` (integer daily units) |
