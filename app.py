import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Sales Forecasting Dashboard",
    layout="wide"
)

st.title("📈 AI-Powered Sales Forecasting Dashboard")
st.markdown("### Final Year Project using Machine Learning + Business Intelligence")

# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data(file):
    # Streamlit returns None until the user selects a file. In that case,
    # load the bundled dataset instead of passing None to pandas.
    source = file
    if source is None:
        source = Path(__file__).with_name("multi_item_sales_with_features.csv")
        if not source.is_file():
            raise FileNotFoundError(
                f"Sample dataset was not found: {source}"
            )

    df = pd.read_csv(source)

    df['date'] = pd.to_datetime(df['date'])

    df = df.sort_values(['item', 'date'])

    return df

uploaded_file = st.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Using the bundled sample dataset. Upload a CSV to use your own data.")

try:
    df = load_data(uploaded_file)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

# =========================================================
# FEATURE ENGINEERING
# =========================================================

@st.cache_data
def feature_engineering(df):

    df['lag_1'] = df.groupby('item')['sales'].shift(1)

    df['lag_7'] = df.groupby('item')['sales'].shift(7)

    df['rolling_mean_7'] = (
        df.groupby('item')['sales']
        .transform(lambda x: x.rolling(7).mean())
    )

    df['rolling_mean_14'] = (
        df.groupby('item')['sales']
        .transform(lambda x: x.rolling(14).mean())
    )

    df['month'] = df['date'].dt.month

    df['year'] = df['date'].dt.year

    df['dayofweek'] = df['date'].dt.dayofweek

    # IMPORTANT FIX
    df['weekofyear'] = (
        df['date']
        .dt
        .isocalendar()
        .week
        .astype(int)
    )

    df['is_weekend'] = (
        df['dayofweek'].isin([5, 6])
    ).astype(int)

    df.dropna(inplace=True)

    return df

df = feature_engineering(df)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("Dashboard Controls")

items = df['item'].unique()

selected_item = st.sidebar.selectbox(
    "Select Item",
    items
)

forecast_days = st.sidebar.slider(
    "Forecast Days",
    30,
    365,
    90
)

selected_year = st.sidebar.selectbox(
    "Select Year",
    sorted(df['year'].unique())
)

# =========================================================
# FILTER DATA
# =========================================================

item_df = df[df['item'] == selected_item].copy()

FEATURES = [
    'lag_1',
    'lag_7',
    'rolling_mean_7',
    'rolling_mean_14',
    'dayofweek',
    'weekofyear',
    'month',
    'is_weekend'
]

X = item_df[FEATURES]

y = item_df['sales']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)

# =========================================================
# MACHINE LEARNING MODELS
# =========================================================

models = {

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),

    "XGBoost": XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42
    )
}

results = []

trained_models = {}

# =========================================================
# TRAIN MODELS
# =========================================================

for name, model in models.items():

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)

    rmse = np.sqrt(
        mean_squared_error(y_test, preds)
    )

    r2 = r2_score(y_test, preds)

    results.append({

        "Model": name,

        "MAE": round(mae, 2),

        "RMSE": round(rmse, 2),

        "R2 Score": round(r2, 2)
    })

    trained_models[name] = {

        "model": model,

        "predictions": preds,

        "mae": mae,

        "rmse": rmse,

        "r2": r2
    }

results_df = pd.DataFrame(results)

# =========================================================
# BEST MODEL
# =========================================================

best_model_name = results_df.sort_values(
    by='MAE'
).iloc[0]['Model']

best_model = trained_models[
    best_model_name
]['model']

best_predictions = trained_models[
    best_model_name
]['predictions']

# =========================================================
# KPI METRICS
# =========================================================

st.subheader("📊 Model Performance")

col1, col2, col3 = st.columns(3)

best_mae = results_df.sort_values(
    by='MAE'
).iloc[0]['MAE']

best_rmse = results_df.sort_values(
    by='RMSE'
).iloc[0]['RMSE']

best_r2 = results_df.sort_values(
    by='R2 Score',
    ascending=False
).iloc[0]['R2 Score']

col1.metric("Best Model", best_model_name)

col2.metric("Lowest MAE", best_mae)

col3.metric("Best R² Score", best_r2)

# =========================================================
# MODEL COMPARISON TABLE
# =========================================================

st.subheader("🤖 Machine Learning Model Comparison")

st.dataframe(results_df)

# =========================================================
# MODEL COMPARISON CHART
# =========================================================

fig_compare = px.bar(
    results_df,
    x='Model',
    y='MAE',
    title='Model Comparison using MAE'
)

st.plotly_chart(
    fig_compare,
    use_container_width=True
)

# =========================================================
# ACTUAL VS PREDICTED
# =========================================================

st.subheader("📈 Actual vs Predicted Sales")

plot_df = item_df.loc[y_test.index].copy()

plot_df['Predicted'] = best_predictions

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=plot_df['date'],
        y=plot_df['sales'],
        mode='lines',
        name='Actual Sales'
    )
)

fig.add_trace(
    go.Scatter(
        x=plot_df['date'],
        y=plot_df['Predicted'],
        mode='lines',
        name='Predicted Sales'
    )
)

fig.update_layout(
    template='plotly_white',
    height=500
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =========================================================
# FEATURE IMPORTANCE
# =========================================================

if best_model_name == "XGBoost":

    st.subheader("🔥 Feature Importance")

    importance_df = pd.DataFrame({

        'Feature': FEATURES,

        'Importance': best_model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by='Importance',
        ascending=False
    )

    fig_imp = px.bar(
        importance_df,
        x='Feature',
        y='Importance',
        title='Feature Importance Analysis'
    )

    st.plotly_chart(
        fig_imp,
        use_container_width=True
    )

# =========================================================
# FORECASTING
# =========================================================

st.subheader("🚀 Future Sales Forecast")

if st.button("Generate Forecast"):

    sales_buffer = item_df['sales'].values.tolist()

    last_date = item_df.iloc[-1]['date']

    future_predictions = []

    residuals = y_test - best_predictions

    std_dev = residuals.std()

    for i in range(forecast_days):

        next_date = last_date + pd.Timedelta(days=i + 1)

        lag1 = sales_buffer[-1]

        lag7 = sales_buffer[-7]

        rm7 = np.mean(sales_buffer[-7:])

        rm14 = np.mean(sales_buffer[-14:])

        dow = next_date.dayofweek

        woy = next_date.isocalendar().week

        month = next_date.month

        weekend = 1 if dow in [5, 6] else 0

        future_x = pd.DataFrame([[
            lag1,
            lag7,
            rm7,
            rm14,
            dow,
            woy,
            month,
            weekend
        ]], columns=FEATURES)

        pred = best_model.predict(future_x)[0]

        lower = pred - 1.96 * std_dev

        upper = pred + 1.96 * std_dev

        future_predictions.append({

            'date': next_date,

            'forecast_sales': round(pred, 2),

            'lower_ci': round(lower, 2),

            'upper_ci': round(upper, 2)
        })

        sales_buffer.append(pred)

    forecast_df = pd.DataFrame(
        future_predictions
    )

    # =====================================================
    # EXECUTIVE SUMMARY
    # =====================================================

    st.subheader("📋 Executive Summary")

    total_sales = forecast_df[
        'forecast_sales'
    ].sum()

    avg_sales = forecast_df[
        'forecast_sales'
    ].mean()

    max_sales = forecast_df[
        'forecast_sales'
    ].max()

    min_sales = forecast_df[
        'forecast_sales'
    ].min()

    trend = (
        "Increasing"
        if forecast_df['forecast_sales'].iloc[-1]
        >
        forecast_df['forecast_sales'].iloc[0]
        else "Decreasing"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Forecast Sales",
        round(total_sales, 2)
    )

    c2.metric(
        "Average Daily Sales",
        round(avg_sales, 2)
    )

    c3.metric(
        "Maximum Forecast",
        round(max_sales, 2)
    )

    c4.metric(
        "Minimum Forecast",
        round(min_sales, 2)
    )

    st.success(
        f"Overall Sales Trend: {trend}"
    )

    # =====================================================
    # FORECAST TABLE
    # =====================================================

    st.subheader("📅 Forecast Data")

    st.dataframe(forecast_df)

    # =====================================================
    # FORECAST CHART
    # =====================================================

    fig2 = go.Figure()

    fig2.add_trace(
        go.Scatter(
            x=forecast_df['date'],
            y=forecast_df['forecast_sales'],
            mode='lines+markers',
            name='Forecast Sales'
        )
    )

    fig2.add_trace(
        go.Scatter(
            x=forecast_df['date'],
            y=forecast_df['upper_ci'],
            line=dict(width=0),
            showlegend=False
        )
    )

    fig2.add_trace(
        go.Scatter(
            x=forecast_df['date'],
            y=forecast_df['lower_ci'],
            fill='tonexty',
            name='95% Confidence Interval'
        )
    )

    fig2.update_layout(
        template='plotly_white',
        height=500,
        title='Future Sales Forecast'
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    # =====================================================
    # MONTHLY ANALYSIS
    # =====================================================

    forecast_df['month'] = (
        forecast_df['date'].dt.month
    )

    monthly_sales = forecast_df.groupby(
        'month'
    )['forecast_sales'].sum().reset_index()

    fig3 = px.bar(
        monthly_sales,
        x='month',
        y='forecast_sales',
        title='Monthly Forecast Sales Distribution'
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # =====================================================
    # DOWNLOAD CSV
    # =====================================================

    csv = forecast_df.to_csv(
        index=False
    ).encode('utf-8')

    st.download_button(
        label='📥 Download Forecast CSV',
        data=csv,
        file_name='forecast_output.csv',
        mime='text/csv'
    )

    # =====================================================
    # PDF REPORT
    # =====================================================

    if st.button("Generate PDF Report"):

        pdf_path = "sales_forecast_report.pdf"

        doc = SimpleDocTemplate(pdf_path)

        styles = getSampleStyleSheet()

        elements = []

        title = Paragraph(
            "AI Sales Forecasting Report",
            styles['Title']
        )

        elements.append(title)

        elements.append(Spacer(1, 12))

        summary = Paragraph(
            f"""
            Best Model: {best_model_name}<br/>
            MAE: {best_mae}<br/>
            RMSE: {best_rmse}<br/>
            R² Score: {best_r2}<br/>
            Total Forecast Sales: {round(total_sales,2)}<br/>
            Average Daily Sales: {round(avg_sales,2)}<br/>
            """,
            styles['BodyText']
        )

        elements.append(summary)

        elements.append(Spacer(1, 12))

        table_data = [
            forecast_df.columns.tolist()
        ] + forecast_df.head(15).values.tolist()

        table = Table(table_data)

        table.setStyle(TableStyle([

            ('BACKGROUND', (0,0), (-1,0), colors.grey),

            ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),

            ('GRID', (0,0), (-1,-1), 1, colors.black),

            ('BACKGROUND', (0,1), (-1,-1), colors.beige)
        ]))

        elements.append(table)

        doc.build(elements)

        with open(pdf_path, "rb") as pdf_file:

            st.download_button(

                label="📄 Download PDF Report",

                data=pdf_file,

                file_name="sales_forecast_report.pdf",

                mime="application/pdf"
            )

# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    "### Developed as a Final Year AI + Business Intelligence Project"
)
