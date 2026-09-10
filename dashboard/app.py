import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "corridor_features.csv"
MODELS_DIR = PROJECT_ROOT / "models"

# ── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FlowCast – Traffic Analytics Dashboard",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stMetric { background: #f8f9fa; border-radius: 8px; padding: 12px; }
    div[data-testid="stMetricValue"] { font-size: 1.8rem; }
    .block-container { padding-top: 1.5rem; }
    h1, h2, h3 { color: #1a1a2e; }
</style>
""", unsafe_allow_html=True)

# ── Constants ───────────────────────────────────────────────────────────────
FEATURE_COLS = [
    'hour', 'is_weekend', 'is_peak', 'sin_hour', 'cos_hour', 'sin_dow', 'cos_dow',
    'rain_flag', 'low_visibility_flag', 'capacity_headroom', 'holiday_peak_interaction',
    'vol_lag_1', 'vol_lag_2', 'vol_lag_48', 'spd_lag_1', 'spd_lag_2', 'spd_lag_48',
    'vol_roll_mean_4', 'vol_roll_std_4', 'vol_roll_mean_8', 'vol_roll_std_8',
]
CONGESTION_MAP = {0: 'Free-flow', 1: 'Moderate', 2: 'Heavy', 3: 'Severe'}
CONGESTION_COLORS = {
    'Free-flow': '#2ecc71',
    'Moderate': '#f39c12',
    'Heavy': '#e74c3c',
    'Severe': '#8e44ad',
}
MODEL_METRICS = {
    'XGBoost Volume': {'type': 'Regression', 'RMSE': 30.09, 'MAPE': 6.60, 'PRD Target': 'MAPE ≤ 12%', 'Status': 'Passed'},
    'XGBoost Congestion': {'type': 'Classification', 'Macro-F1': 0.976, 'PRD Target': 'F1 ≥ 0.80', 'Status': 'Passed'},
    'Random Forest Accident': {'type': 'Classification', 'ROC-AUC': 0.619, 'PRD Target': 'AUC ≥ 0.75', 'Status': 'Below target'},
    'LSTM Volume': {'type': 'Sequence', 'RMSE': 113.23, 'MAPE': 20.82, 'PRD Target': 'Beat XGBoost', 'Status': 'Not met'},
}


# ════════════════════════════════════════════════════════════════════════════
#  CACHED LOADERS
# ════════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=3600)
def load_data():
    df = pd.read_csv(DATA_PATH)
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.sort_values('datetime').reset_index(drop=True)
    return df

@st.cache_resource
def load_models():
    vol_model = joblib.load(MODELS_DIR / "volume_xgb_model.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    cong_model = joblib.load(MODELS_DIR / "congestion_xgb_model.joblib")
    acc_model = joblib.load(MODELS_DIR / "accident_rf_model.joblib")
    return vol_model, scaler, cong_model, acc_model


# ════════════════════════════════════════════════════════════════════════════
#  PREDICTION HELPER
# ════════════════════════════════════════════════════════════════════════════
def predict_batch(df_slice, vol_model, scaler, cong_model, acc_model):
    X = df_slice[FEATURE_COLS].values
    X_scaled = scaler.transform(X)
    vol_preds = vol_model.predict(X_scaled)
    cong_preds = cong_model.predict(X_scaled)
    cong_probs = cong_model.predict_proba(X_scaled)
    acc_probs = acc_model.predict_proba(X_scaled)[:, 1]
    result = df_slice[['road_id', 'road_name', 'datetime', 'traffic_volume', 'avg_speed', 'congestion_level']].copy()
    result['pred_volume'] = vol_preds
    result['pred_congestion'] = [CONGESTION_MAP[c] for c in cong_preds]
    result['pred_congestion_conf'] = cong_probs.max(axis=1)
    result['pred_accident_risk'] = acc_probs
    return result


# ════════════════════════════════════════════════════════════════════════════
#  SIDEBAR NAVIGATION
# ════════════════════════════════════════════════════════════════════════════
st.sidebar.title("🚦 FlowCast")
st.sidebar.markdown("**Traffic Flow Prediction & Analytics**")
st.sidebar.divider()

VIEWS = [
    "📊  Live Prediction",
    "📈  Historical Trends",
    "🗺️  Congestion Heatmap",
    "🔀  Road Comparison",
    "🎯  Model Performance",
    "🌲  Feature Importance",
    "📉  Forecast Visualisation",
    "📏  Prediction Confidence",
    "🌦️  Weather vs Traffic",
]
selected_view = st.sidebar.radio("Navigation", VIEWS, label_visibility="collapsed")

st.sidebar.divider()
st.sidebar.caption("FlowCast v1.0 – Module 7")


# ════════════════════════════════════════════════════════════════════════════
#  MAIN CONTENT
# ════════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=300)
def get_predictions(df, vol_model_p, scaler_p, cong_model_p, acc_model_p):
    return predict_batch(df, vol_model_p, scaler_p, cong_model_p, acc_model_p)


# ── 1. LIVE PREDICTION ─────────────────────────────────────────────────────
if selected_view == "📊  Live Prediction":
    st.title("📊 Live Prediction")
    st.markdown("Model predictions for the **most recent 30-minute window** per road segment.")

    vol_model, scaler, cong_model, acc_model = load_models()
    df = load_data()

    latest_dt = df['datetime'].max()
    live_df = df[df['datetime'] == latest_dt].copy()

    if live_df.empty:
        st.warning("No data available for the latest timestamp.")
        st.stop()

    preds = predict_batch(live_df, vol_model, scaler, cong_model, acc_model)

    st.subheader(f"Timestamp: {latest_dt.strftime('%Y-%m-%d %H:%M')}")
    cols = st.columns(len(preds))
    for i, (_, row) in enumerate(preds.iterrows()):
        with cols[i]:
            st.metric(
                label=f"🛣️ {row['road_name']}",
                value=f"{row['pred_volume']:.0f} vehicles",
                delta=f"{row['pred_volume'] - row['traffic_volume']:.0f} vs actual",
            )
            cong_color = CONGESTION_COLORS.get(row['pred_congestion'], '#999')
            st.markdown(
                f"**Congestion:** <span style='color:{cong_color}'>"
                f"{row['pred_congestion']}</span> "
                f"({row['pred_congestion_conf']:.1%} conf.)",
                unsafe_allow_html=True,
            )
            risk = row['pred_accident_risk']
            risk_color = '#e74c3c' if risk > 0.5 else '#f39c12' if risk > 0.3 else '#2ecc71'
            st.markdown(
                f"**Accident Risk:** <span style='color:{risk_color}'>"
                f"{risk:.1%}</span>",
                unsafe_allow_html=True,
            )

    st.divider()
    st.subheader("Detailed Predictions Table")
    st.dataframe(
        preds.style.format({
            'pred_volume': '{:.0f}',
            'traffic_volume': '{:.0f}',
            'pred_accident_risk': '{:.1%}',
            'pred_congestion_conf': '{:.1%}',
        }),
        use_container_width=True,
        hide_index=True,
    )

    # Future forecast: next 24 hours
    st.divider()
    st.subheader("24-Hour Volume Forecast (All Segments)")
    recent = df[df['road_name'] == preds['road_name'].iloc[0]].tail(48)
    future_features = recent[FEATURE_COLS].values
    future_scaled = scaler.transform(future_features)
    future_vol = vol_model.predict(future_scaled)
    future_times = recent['datetime'].values

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=future_times, y=recent['traffic_volume'].values,
        mode='lines', name='Actual', line=dict(color='#3498db'),
    ))
    fig.add_trace(go.Scatter(
        x=future_times, y=future_vol,
        mode='lines+markers', name='Predicted', line=dict(color='#e74c3c', dash='dash'),
    ))
    fig.update_layout(
        xaxis_title='Time', yaxis_title='Traffic Volume',
        template='plotly_white', height=400,
    )
    st.plotly_chart(fig, use_container_width=True)


# ── 2. HISTORICAL TRENDS ───────────────────────────────────────────────────
elif selected_view == "📈  Historical Trends":
    st.title("📈 Historical Trends")
    st.markdown("Volume and speed trends over time, with peak-hour highlighting.")

    df = load_data()
    roads = df['road_name'].unique()
    sel_road = st.selectbox("Select Road Segment", roads)

    road_df = df[df['road_name'] == sel_road].copy()

    col1, col2 = st.columns(2)
    with col1:
        show_vol = st.checkbox("Traffic Volume", value=True)
    with col2:
        show_spd = st.checkbox("Average Speed", value=True)

    # Daily aggregation for cleaner trends
    daily = road_df.set_index('datetime').resample('D').agg({
        'traffic_volume': 'mean',
        'avg_speed': 'mean',
        'is_peak': 'sum',
    }).reset_index()

    fig = make_subplots(rows=1, cols=1)
    if show_vol:
        fig.add_trace(go.Scatter(
            x=daily['datetime'], y=daily['traffic_volume'],
            mode='lines', name='Avg Daily Volume',
            line=dict(color='#3498db', width=2),
        ))
    if show_spd:
        fig.add_trace(go.Scatter(
            x=daily['datetime'], y=daily['avg_speed'],
            mode='lines', name='Avg Daily Speed',
            line=dict(color='#2ecc71', width=2), yaxis='y2',
        ))
    fig.update_layout(
        title=f"{sel_road} – Daily Trends",
        xaxis_title='Date',
        yaxis_title='Traffic Volume',
        yaxis2=dict(title='Speed (km/h)', overlaying='y', side='right'),
        template='plotly_white', height=450,
        legend=dict(orientation='h', yanchor='bottom', y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Hourly pattern
    st.subheader("Average Hourly Pattern")
    hourly = road_df.groupby('hour').agg({
        'traffic_volume': 'mean',
        'avg_speed': 'mean',
    }).reset_index()

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=hourly['hour'], y=hourly['traffic_volume'],
        name='Volume', marker_color='#3498db',
    ))
    fig2.add_trace(go.Scatter(
        x=hourly['hour'], y=hourly['avg_speed'],
        mode='lines+markers', name='Speed',
        line=dict(color='#e74c3c', width=2), yaxis='y2',
    ))
    fig2.update_layout(
        title=f"{sel_road} – Hourly Traffic Pattern",
        xaxis_title='Hour of Day',
        yaxis_title='Avg Volume',
        yaxis2=dict(title='Avg Speed (km/h)', overlaying='y', side='right'),
        template='plotly_white', height=400,
        xaxis=dict(dtick=1),
    )
    st.plotly_chart(fig2, use_container_width=True)


# ── 3. CONGESTION HEATMAP ──────────────────────────────────────────────────
elif selected_view == "🗺️  Congestion Heatmap":
    st.title("🗺️ Congestion Heatmap")
    st.markdown("Segment × time-of-day grid coloured by average congestion severity.")

    df = load_data()
    cong_order = {'Free-flow': 0, 'Moderate': 1, 'Heavy': 2, 'Severe': 3}
    df['cong_int'] = df['congestion_level'].map(cong_order)

    heatmap_agg = df.groupby(['road_name', 'hour'])['cong_int'].mean().reset_index()
    pivot = heatmap_agg.pivot(index='road_name', columns='hour', values='cong_int')

    fig = px.imshow(
        pivot.values,
        x=[f"{h:02d}:00" for h in pivot.columns],
        y=pivot.index,
        color_continuous_scale=[
            [0.0, '#2ecc71'], [0.33, '#f39c12'], [0.66, '#e74c3c'], [1.0, '#8e44ad']
        ],
        labels=dict(color="Congestion"),
        aspect='auto',
    )
    fig.update_layout(
        title="Average Congestion Severity by Road & Hour",
        xaxis_title="Hour of Day",
        yaxis_title="Road Segment",
        template='plotly_white', height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Congestion distribution
    st.subheader("Congestion Level Distribution")
    cong_counts = df['congestion_level'].value_counts().reindex(['Free-flow', 'Moderate', 'Heavy', 'Severe'])
    fig_pie = px.pie(
        names=cong_counts.index, values=cong_counts.values,
        color=cong_counts.index,
        color_discrete_map=CONGESTION_COLORS,
        hole=0.4,
    )
    fig_pie.update_layout(template='plotly_white', height=350)
    st.plotly_chart(fig_pie, use_container_width=True)


# ── 4. ROAD COMPARISON ─────────────────────────────────────────────────────
elif selected_view == "🔀  Road Comparison":
    st.title("🔀 Road Comparison")
    st.markdown("Side-by-side comparison of traffic metrics across road segments.")

    df = load_data()

    metrics_agg = df.groupby('road_name').agg({
        'traffic_volume': ['mean', 'std', 'median'],
        'avg_speed': ['mean', 'std'],
        'occupancy': 'mean',
        'accident_count': 'sum',
        'congestion_level': lambda x: (x == 'Heavy').sum() + (x == 'Severe').sum(),
    }).reset_index()
    metrics_agg.columns = [
        'road_name', 'avg_volume', 'std_volume', 'median_volume',
        'avg_speed', 'std_speed', 'avg_occupancy', 'total_accidents', 'heavy_severe_count',
    ]

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Avg Traffic Volume', 'Avg Speed', 'Total Accidents', 'Heavy+Severe Windows'),
    )
    fig.add_trace(go.Bar(
        x=metrics_agg['road_name'], y=metrics_agg['avg_volume'],
        marker_color='#3498db', name='Volume', showlegend=False,
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=metrics_agg['road_name'], y=metrics_agg['avg_speed'],
        marker_color='#2ecc71', name='Speed', showlegend=False,
    ), row=1, col=2)
    fig.add_trace(go.Bar(
        x=metrics_agg['road_name'], y=metrics_agg['total_accidents'],
        marker_color='#e74c3c', name='Accidents', showlegend=False,
    ), row=2, col=1)
    fig.add_trace(go.Bar(
        x=metrics_agg['road_name'], y=metrics_agg['heavy_severe_count'],
        marker_color='#8e44ad', name='Congestion', showlegend=False,
    ), row=2, col=2)
    fig.update_layout(template='plotly_white', height=600, showlegend=False)
    fig.update_xaxes(tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(metrics_agg.round(2), use_container_width=True, hide_index=True)


# ── 5. MODEL PERFORMANCE ───────────────────────────────────────────────────
elif selected_view == "🎯  Model Performance":
    st.title("🎯 Model Performance")
    st.markdown("Evaluation metrics for all trained models against PRD success criteria.")

    st.subheader("Summary Table")
    perf_df = pd.DataFrame(MODEL_METRICS).T.reset_index().rename(columns={'index': 'Model'})
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    # Metrics visualisation
    st.subheader("Volume Forecasting – Model Comparison")
    vol_models = ['Linear Reg.\n(Scratch)', 'Random Forest', 'XGBoost', 'LSTM']
    vol_rmses = [68.25, 39.85, 30.09, 113.23]
    vol_mapes = [17.51, 8.18, 6.60, 20.82]

    fig = make_subplots(rows=1, cols=2, subplot_titles=('RMSE (lower is better)', 'MAPE % (lower is better)'))
    fig.add_trace(go.Bar(
        x=vol_models, y=vol_rmses,
        marker_color=['#95a5a6', '#3498db', '#2ecc71', '#e74c3c'],
        text=[f'{v:.1f}' for v in vol_rmses], textposition='outside',
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=vol_models, y=vol_mapes,
        marker_color=['#95a5a6', '#3498db', '#2ecc71', '#e74c3c'],
        text=[f'{v:.1f}%' for v in vol_mapes], textposition='outside',
    ), row=1, col=2)
    fig.add_hline(y=12, line_dash="dash", line_color="red", annotation_text="PRD Target (12%)", row=1, col=2)
    fig.update_layout(template='plotly_white', height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Classification Models")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Congestion Macro-F1", "0.976", "Target: ≥ 0.80 ✓")
    with col2:
        st.metric("Accident Risk ROC-AUC", "0.619", "Target: ≥ 0.75 ✗")

    st.info(
        "**Key Takeaway:** XGBoost is the production winner for volume (MAPE 6.60%) and congestion (F1 0.976). "
        "The LSTM underperformed on this tabular dataset. Accident risk model needs more features to reach the 0.75 AUC target."
    )

    st.subheader("Time-Based Split Details")
    st.markdown("""
    | Period | Rows | Purpose |
    |--------|------|---------|
    | Jan – Apr 2025 | 135,656 | Training set |
    | May 2025 | 35,413 | Test set (held-out) |
    """)


# ── 6. FEATURE IMPORTANCE ──────────────────────────────────────────────────
elif selected_view == "🌲  Feature Importance":
    st.title("🌲 Feature Importance")
    st.markdown("Ranked drivers of predictions from tree ensemble models.")

    vol_model, scaler, cong_model, acc_model = load_models()

    vol_imp = pd.DataFrame({
        'Feature': FEATURE_COLS,
        'Importance': vol_model.feature_importances_,
    }).sort_values('Importance', ascending=True)

    cong_imp = pd.DataFrame({
        'Feature': FEATURE_COLS,
        'Importance': cong_model.feature_importances_,
    }).sort_values('Importance', ascending=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Volume Model (XGBoost)")
        fig1 = px.bar(
            vol_imp, x='Importance', y='Feature', orientation='h',
            color='Importance', color_continuous_scale='Blues',
        )
        fig1.update_layout(template='plotly_white', height=550, showlegend=False)
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        st.subheader("Congestion Model (XGBoost)")
        fig2 = px.bar(
            cong_imp, x='Importance', y='Feature', orientation='h',
            color='Importance', color_continuous_scale='Oranges',
        )
        fig2.update_layout(template='plotly_white', height=550, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Top 5 Features by Model")
    top5_vol = vol_imp.tail(5).sort_values('Importance', ascending=False)
    top5_cong = cong_imp.tail(5).sort_values('Importance', ascending=False)
    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**Volume**")
        for _, r in top5_vol.iterrows():
            st.markdown(f"- `{r['Feature']}` — {r['Importance']:.4f}")
    with col4:
        st.markdown("**Congestion**")
        for _, r in top5_cong.iterrows():
            st.markdown(f"- `{r['Feature']}` — {r['Importance']:.4f}")


# ── 7. FORECAST VISUALISATION ──────────────────────────────────────────────
elif selected_view == "📉  Forecast Visualisation":
    st.title("📉 Forecast Visualisation")
    st.markdown("Predicted vs actual traffic volume across the test horizon.")

    vol_model, scaler, cong_model, acc_model = load_models()
    df = load_data()
    test_df = df[df['datetime'] >= '2025-05-01'].copy()

    roads = test_df['road_name'].unique()
    sel_road = st.selectbox("Select Road Segment", roads)

    road_test = test_df[test_df['road_name'] == sel_road].copy()
    X_test = road_test[FEATURE_COLS].values
    X_scaled = scaler.transform(X_test)
    preds = vol_model.predict(X_scaled)

    road_test = road_test.reset_index(drop=True)
    road_test['predicted'] = preds
    road_test['error'] = road_test['predicted'] - road_test['traffic_volume']

    # Downsample for plot if too many points
    plot_df = road_test.tail(200)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=plot_df['datetime'], y=plot_df['traffic_volume'],
        mode='lines', name='Actual', line=dict(color='#3498db', width=2),
    ))
    fig.add_trace(go.Scatter(
        x=plot_df['datetime'], y=plot_df['predicted'],
        mode='lines', name='Predicted', line=dict(color='#e74c3c', width=2, dash='dash'),
    ))
    fig.update_layout(
        title=f"{sel_road} – Predicted vs Actual Volume (Last 100 Windows)",
        xaxis_title='Time', yaxis_title='Traffic Volume',
        template='plotly_white', height=450,
        legend=dict(orientation='h', yanchor='bottom', y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Error distribution
    st.subheader("Prediction Error Distribution")
    fig_err = px.histogram(
        road_test['error'], nbins=50,
        labels={'value': 'Error (Predicted - Actual)'},
        color_discrete_sequence=['#3498db'],
    )
    fig_err.add_vline(x=0, line_dash='dash', line_color='red')
    fig_err.update_layout(template='plotly_white', height=350)
    st.plotly_chart(fig_err, use_container_width=True)

    # Per-segment metrics
    st.subheader("Test Set Metrics per Segment")
    from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
    metrics_list = []
    for road in roads:
        r_df = test_df[test_df['road_name'] == road].copy()
        r_preds = vol_model.predict(scaler.transform(r_df[FEATURE_COLS].values))
        rmse = np.sqrt(mean_squared_error(r_df['traffic_volume'], r_preds))
        mape = mean_absolute_percentage_error(r_df['traffic_volume'], r_preds) * 100
        metrics_list.append({'Road': road, 'RMSE': round(rmse, 2), 'MAPE %': round(mape, 2)})
    st.dataframe(pd.DataFrame(metrics_list), use_container_width=True, hide_index=True)


# ── 8. PREDICTION CONFIDENCE ───────────────────────────────────────────────
elif selected_view == "📏  Prediction Confidence":
    st.title("📏 Prediction Confidence")
    st.markdown("Uncertainty bands around traffic volume forecasts.")

    vol_model, scaler, cong_model, acc_model = load_models()
    df = load_data()
    test_df = df[df['datetime'] >= '2025-05-01'].copy()

    roads = test_df['road_name'].unique()
    sel_road = st.selectbox("Select Road Segment", roads)

    road_test = test_df[test_df['road_name'] == sel_road].copy().reset_index(drop=True)
    X_scaled = scaler.transform(road_test[FEATURE_COLS].values)
    preds = vol_model.predict(X_scaled)

    # Estimate uncertainty from prediction residuals (bootstrap-style)
    # Use per-hour-of-day residual std as the confidence band
    road_test['pred_volume'] = preds
    road_test['residual'] = preds - road_test['traffic_volume'].values

    # Get residual std per hour
    res_std = road_test.groupby('hour')['residual'].std().to_dict()
    global_std = road_test['residual'].std()

    road_test['pred_std'] = road_test['hour'].map(res_std).fillna(global_std)

    plot_df = road_test.tail(120)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=plot_df['datetime'], y=plot_df['pred_volume'] + 1.96 * plot_df['pred_std'],
        mode='lines', line=dict(width=0), showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=plot_df['datetime'], y=plot_df['pred_volume'] - 1.96 * plot_df['pred_std'],
        mode='lines', fill='tonexty', fillcolor='rgba(231,76,60,0.15)',
        line=dict(width=0), name='95% CI',
    ))
    fig.add_trace(go.Scatter(
        x=plot_df['datetime'], y=plot_df['pred_volume'],
        mode='lines', name='Predicted', line=dict(color='#e74c3c', width=2),
    ))
    fig.add_trace(go.Scatter(
        x=plot_df['datetime'], y=plot_df['traffic_volume'],
        mode='markers', name='Actual', marker=dict(color='#3498db', size=4),
    ))
    fig.update_layout(
        title=f"{sel_road} – Forecast with 95% Confidence Interval",
        xaxis_title='Time', yaxis_title='Traffic Volume',
        template='plotly_white', height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Congestion confidence
    st.subheader("Congestion Prediction Confidence")
    X_scaled_c = scaler.transform(road_test[FEATURE_COLS].values)
    cong_probs = cong_model.predict_proba(X_scaled_c)
    cong_preds = cong_model.predict(X_scaled_c)

    cong_df = pd.DataFrame({
        'datetime': road_test['datetime'].values,
        'predicted_level': [CONGESTION_MAP[c] for c in cong_preds],
        'confidence': cong_probs.max(axis=1),
    }).tail(120)

    fig2 = px.bar(
        cong_df, x='datetime', y='confidence', color='predicted_level',
        color_discrete_map=CONGESTION_COLORS,
        labels={'confidence': 'Prediction Confidence', 'predicted_level': 'Congestion Level'},
    )
    fig2.update_layout(
        title="Congestion Prediction Confidence Over Time",
        template='plotly_white', height=400,
        xaxis_title='Time', yaxis_title='Confidence',
    )
    st.plotly_chart(fig2, use_container_width=True)


# ── 9. WEATHER VS TRAFFIC ──────────────────────────────────────────────────
elif selected_view == "🌦️  Weather vs Traffic":
    st.title("🌦️ Weather vs Traffic")
    st.markdown("How weather conditions impact traffic flow and model predictions.")

    df = load_data()

    # Weather condition impact
    st.subheader("Traffic by Weather Condition")
    weather_agg = df.groupby('weather_condition').agg({
        'traffic_volume': 'mean',
        'avg_speed': 'mean',
        'rainfall': 'mean',
    }).reset_index().sort_values('traffic_volume', ascending=False)

    col1, col2 = st.columns(2)
    with col1:
        fig1 = px.bar(
            weather_agg, x='weather_condition', y='traffic_volume',
            color='weather_condition', color_discrete_sequence=px.colors.qualitative.Set2,
            labels={'traffic_volume': 'Avg Volume', 'weather_condition': 'Condition'},
        )
        fig1.update_layout(template='plotly_white', height=350, showlegend=False)
        st.plotly_chart(fig1, use_container_width=True)
    with col2:
        fig2 = px.bar(
            weather_agg, x='weather_condition', y='avg_speed',
            color='weather_condition', color_discrete_sequence=px.colors.qualitative.Set2,
            labels={'avg_speed': 'Avg Speed (km/h)', 'weather_condition': 'Condition'},
        )
        fig2.update_layout(template='plotly_white', height=350, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    # Rainfall vs Volume scatter
    st.subheader("Rainfall vs Traffic Volume")
    sample = df.sample(min(2000, len(df)), random_state=42)
    fig3 = px.scatter(
        sample, x='rainfall', y='traffic_volume',
        color='congestion_level', color_discrete_map=CONGESTION_COLORS,
        opacity=0.5, trendline='ols',
        labels={'rainfall': 'Rainfall (mm)', 'traffic_volume': 'Traffic Volume'},
    )
    fig3.update_layout(template='plotly_white', height=450)
    st.plotly_chart(fig3, use_container_width=True)

    # Visibility impact
    st.subheader("Visibility Impact")
    df['visibility_band'] = pd.cut(
        df['visibility'],
        bins=[0, 500, 1000, 2000, 5000, float('inf')],
        labels=['< 500m', '500-1000m', '1-2km', '2-5km', '> 5km'],
    )
    vis_agg = df.groupby('visibility_band', observed=True).agg({
        'traffic_volume': 'mean',
        'avg_speed': 'mean',
    }).reset_index()

    fig4 = make_subplots(rows=1, cols=2, subplot_titles=('Avg Volume', 'Avg Speed'))
    fig4.add_trace(go.Bar(
        x=vis_agg['visibility_band'], y=vis_agg['traffic_volume'],
        marker_color='#3498db',
    ), row=1, col=1)
    fig4.add_trace(go.Bar(
        x=vis_agg['visibility_band'], y=vis_agg['avg_speed'],
        marker_color='#2ecc71',
    ), row=1, col=2)
    fig4.update_layout(template='plotly_white', height=380, showlegend=False)
    st.plotly_chart(fig4, use_container_width=True)

    # Peak vs non-peak in rain
    st.subheader("Peak Hour × Rain Interaction")
    rain_peak = df.groupby(['is_peak', 'rain_flag']).agg({
        'traffic_volume': 'mean',
    }).reset_index()
    rain_peak['period'] = rain_peak.apply(lambda r: ('Peak' if r['is_peak'] else 'Off-peak') + (' + Rain' if r['rain_flag'] else ''), axis=1)

    fig5 = px.bar(
        rain_peak, x='period', y='traffic_volume',
        color='period', color_discrete_map={
            'Peak': '#e74c3c', 'Off-peak': '#3498db',
            'Peak + Rain': '#e67e22', 'Off-peak + Rain': '#9b59b6',
        },
        labels={'traffic_volume': 'Avg Volume', 'period': 'Condition'},
    )
    fig5.update_layout(template='plotly_white', height=380, showlegend=False)
    st.plotly_chart(fig5, use_container_width=True)
