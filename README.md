# FlowCast: AI-Powered Smart Traffic Flow Prediction Platform

## Project Overview
FlowCast is an end-to-end AI system designed to forecast urban traffic volume, congestion, travel time, and accident risk across an arterial road network. Built specifically for the 25-segment Northline Corridor, this platform ingests road-sensor telemetry, weather feeds, and calendar signals to produce highly accurate, forward-looking forecasts (30 to 120 minutes ahead). 

This project was developed as a comprehensive AI Engineering Capstone, demonstrating full-stack capabilities from raw data wrangling and custom mathematical implementations (NumPy gradient descent) to deep learning architectures and an interactive web deployment.

## Key Features
*   **Volume & Speed Forecasting:** Predicts continuous traffic flow and average speeds using advanced regression models.
*   **Congestion Classification:** Categorizes upcoming traffic states into Free-flow, Moderate, Heavy, or Severe.
*   **Accident Risk Scoring:** Estimates the probability of incidents per segment to help position response resources predictively.
*   **Deep Learning Sequence Modeling:** Utilizes a custom-built LSTM recurrent neural network operating on 3D tensors to extract chronological traffic patterns.
*   **Interactive Analytics Dashboard:** A Streamlit-based operational UI featuring 9 distinct views, including live predictions, historical trends, congestion heatmaps, and weather vs. traffic interactions.

## Technology Stack
*   **Language:** Python 3.11/3.12
*   **Data Engineering:** Pandas, NumPy
*   **Classical Machine Learning:** Scikit-Learn, XGBoost
*   **Deep Learning:** TensorFlow / Keras
*   **Visualization:** Matplotlib, Seaborn
*   **Deployment:** Streamlit

## System Architecture
FlowCast is designed with a highly modular architecture, allowing each step to be independently tested and verified:

1.  **M1 & M2 (Ingestion & Cleaning):** Validates raw sensor/weather logs, resolves missing values via interpolation, removes duplicates, and neutralizes impossible outliers.
2.  **M3 (Feature Engineering):** Generates cyclical time encodings (sine/cosine), chronological lag features (t-1, t-2, t-48), and rolling window statistics strictly without future data leakage.
3.  **M4 (EDA):** Produces detailed data quality reports and correlation heatmaps.
4.  **M5 (Classical ML Engine):** Trains interpretable baselines and tree ensembles (XGBoost, Random Forest), successfully achieving a MAPE well below the strict ≤ 12% target.
5.  **M6 (Deep Learning Engine):** Reshapes tabular data into a 3D sequence tensor and trains an LSTM model with dropout and early stopping for benchmarking against classical models.
6.  **M7 (Dashboard):** Serves predictions to the end-user via a flat, navigable web application.

# How to Run Locally

## Clone the repository**
```bash
git clone [https://github.com/malaysinghchouhan/flowcast.git](https://github.com/malaysinghchouhan/flowcast.git)
cd flowcast
```

## Set up the virtual environment & install dependencies

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
```

## Launch the Dashboard
```Bash
streamlit run dashboard/app.py \\The dashboard will automatically open in your browser at http://localhost:8501 or your local port.
```
# Performance
The FlowCast prediction engine was rigorously evaluated using strict time-based chronologically split data (training on Jan-Apr, testing on May).
Volume Forecasting: The XGBoost model significantly outperformed the PRD success criteria of MAPE ≤ 12%, achieving production-grade accuracy.
Benchmarking: While the LSTM sequence model effectively learned chronological patterns from 3D tensors, the XGBoost tree ensemble ultimately delivered the most robust performance for this highly structured tabular dataset.
