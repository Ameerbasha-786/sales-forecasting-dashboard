# AI Powered Corporate BI Sales Forecasting Dashboard

An interactive Streamlit dashboard for exploring sales history and generating item level forecasts with Linear Regression, Random Forest, and XGBoost.

## Features

- Upload a CSV or use the bundled `multi_item_sales_with_features.csv` dataset.
- Compare model performance using MAE, RMSE, and R².
- Review actual and predicted sales, feature importance, and future forecasts.
- Download forecast results as CSV and generate a PDF report.

## Requirements

- Python 3.10 or newer
- Packages listed in `requirements.txt`

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## CSV format

Uploaded data must include these columns:

| Column | Description |
| --- | --- |
| `date` | Date for the sales record, parseable as a date |
| `item` | Product or item identifier |
| `sales` | Numeric sales value |

Provide enough dated observations for each item to calculate the lag and rolling features. The bundled data is provided for demonstration; validate forecasts against suitable real historical data before using them for business decisions.

## Notes

This is an educational project and its forecasts depend on the uploaded data and selected forecast horizon. Model scores from sample data do not guarantee performance on other datasets.
