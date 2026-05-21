import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Dense, Dropout, LSTM
from keras.models import Sequential, load_model
import os
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="StockSight · AI Prediction Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Serif+Display&family=Inter:wght@300;400;500;600&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0a0e1a;
    color: #e2e8f0;
}

/* Main background */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1526 50%, #0a0e1a 100%);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0d1526;
    border-right: 1px solid #1e2d4a;
}
section[data-testid="stSidebar"] * {
    color: #cbd5e1 !important;
}

/* Title styling */
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 3.2rem;
    background: linear-gradient(90deg, #38bdf8, #818cf8, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -1px;
    line-height: 1.1;
    margin-bottom: 0.2rem;
}
.hero-sub {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #475569;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 2rem;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(145deg, #111827, #1a2540);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-2px); }
.metric-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 0.3rem;
}
.metric-value {
    font-family: 'DM Serif Display', serif;
    font-size: 1.8rem;
    color: #38bdf8;
}
.metric-delta {
    font-size: 0.75rem;
    margin-top: 0.2rem;
}
.delta-up { color: #34d399; }
.delta-down { color: #f87171; }

/* Section headers */
.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #38bdf8;
    letter-spacing: 4px;
    text-transform: uppercase;
    border-left: 3px solid #38bdf8;
    padding-left: 0.8rem;
    margin: 2rem 0 1rem 0;
}

/* Progress bar override */
.stProgress > div > div { background-color: #38bdf8 !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #1d4ed8, #4f46e5);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1.5rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    letter-spacing: 1px;
    transition: all 0.2s;
    width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(90deg, #2563eb, #6366f1);
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(99,102,241,0.4);
}

/* Selectbox & Inputs */
.stSelectbox > div > div,
.stTextInput > div > div > input,
.stDateInput > div > div > input {
    background: #111827 !important;
    border: 1px solid #1e3a5f !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.8rem !important;
}

/* Alert / info */
.stAlert { border-radius: 10px; border: 1px solid #1e3a5f; }

/* Divider */
hr { border-color: #1e2d4a; }

/* Chart container */
.chart-container {
    background: #0d1526;
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 1rem;
}

/* Ticker badge */
.ticker-badge {
    display: inline-block;
    background: linear-gradient(90deg, #0c2a4a, #0f3460);
    border: 1px solid #38bdf8;
    border-radius: 20px;
    padding: 0.2rem 0.9rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.85rem;
    color: #38bdf8;
    letter-spacing: 2px;
    margin-bottom: 1rem;
}

/* Status badge */
.status-live {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(52,211,153,0.1);
    border: 1px solid #34d399;
    border-radius: 20px;
    padding: 0.2rem 0.8rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #34d399;
    letter-spacing: 1px;
}
.dot { width:7px; height:7px; background:#34d399; border-radius:50%;
       animation: pulse 1.5s infinite; }
@keyframes pulse {
    0%,100% { opacity:1; transform:scale(1); }
    50%      { opacity:.5; transform:scale(1.3); }
}
</style>
""", unsafe_allow_html=True)

# ─── Matplotlib dark theme ────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d1526",
    "axes.facecolor":   "#0d1526",
    "axes.edgecolor":   "#1e3a5f",
    "axes.labelcolor":  "#94a3b8",
    "xtick.color":      "#475569",
    "ytick.color":      "#475569",
    "grid.color":       "#1e2d4a",
    "grid.linewidth":   0.6,
    "text.color":       "#e2e8f0",
    "legend.facecolor": "#111827",
    "legend.edgecolor": "#1e3a5f",
    "font.family":      "monospace",
})

# ─── Helper functions ─────────────────────────────────────────────────────────
POPULAR_STOCKS = {
    "GOOG  — Alphabet": "GOOG",
    "AAPL  — Apple": "AAPL",
    "MSFT  — Microsoft": "MSFT",
    "AMZN  — Amazon": "AMZN",
    "TSLA  — Tesla": "TSLA",
    "NVDA  — NVIDIA": "NVDA",
    "META  — Meta": "META",
    "RELIANCE.NS — Reliance": "RELIANCE.NS",
    "TCS.NS — Tata Consultancy": "TCS.NS",
    "Custom ticker…": "__custom__",
}

@st.cache_data(show_spinner=False)
def load_data(ticker, start, end):
    data = yf.download(ticker, start=start, end=end, progress=False)
    data.reset_index(inplace=True)
    return data

def build_model(input_shape):
    model = Sequential([
        LSTM(50,  activation='relu', return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(60,  activation='relu', return_sequences=True),
        Dropout(0.3),
        LSTM(80,  activation='relu', return_sequences=True),
        Dropout(0.4),
        LSTM(120, activation='relu'),
        Dropout(0.5),
        Dense(1),
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def make_sequences(scaled, window=100):
    x, y = [], []
    for i in range(window, len(scaled)):
        x.append(scaled[i-window:i])
        y.append(scaled[i, 0])
    return np.array(x), np.array(y)

def styled_fig():
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.grid(True, linestyle="--", alpha=0.4)
    return fig, ax

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 1.5rem 0;'>
      <div style='font-family:"DM Serif Display",serif; font-size:1.6rem;
                  background:linear-gradient(90deg,#38bdf8,#818cf8);
                  -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
        StockSight
      </div>
      <div style='font-family:"Space Mono",monospace; font-size:0.6rem;
                  color:#475569; letter-spacing:3px;'>AI · LSTM · PREDICTION</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">📌 Stock Selection</div>', unsafe_allow_html=True)
    stock_choice = st.selectbox("Pick a stock", list(POPULAR_STOCKS.keys()), index=0)

    if POPULAR_STOCKS[stock_choice] == "__custom__":
        ticker = st.text_input("Enter ticker symbol", "GOOG").upper().strip()
    else:
        ticker = POPULAR_STOCKS[stock_choice]

    st.markdown('<div class="section-header">📅 Date Range</div>', unsafe_allow_html=True)
    col_s, col_e = st.columns(2)
    with col_s:
        start_date = st.date_input("From", value=pd.to_datetime("2012-01-01"))
    with col_e:
        end_date = st.date_input("To",   value=pd.to_datetime("2022-12-31"))

    st.markdown('<div class="section-header">⚙️ Model Config</div>', unsafe_allow_html=True)
    epochs     = st.slider("Epochs",       min_value=5,  max_value=100, value=50, step=5)
    batch_size = st.slider("Batch Size",   min_value=16, max_value=128, value=32, step=16)
    window     = st.slider("Lookback (days)", 50, 200, 100, 10)
    train_split = st.slider("Train split %", 60, 90, 80) / 100

    st.markdown("---")
    run_btn = st.button("🚀  Run Prediction")

    st.markdown("""
    <div style='font-family:"Space Mono",monospace; font-size:0.6rem;
                color:#2d3f5a; text-align:center; margin-top:1rem;'>
      Model: 4-layer LSTM · Scaler: MinMax<br>Optimizer: Adam · Loss: MSE
    </div>
    """, unsafe_allow_html=True)

# ─── Hero Header ─────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">Stock Market Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Powered by LSTM Neural Networks &nbsp;·&nbsp; yFinance Data</div>', unsafe_allow_html=True)

if not run_btn:
    st.markdown("""
    <div style='background:linear-gradient(135deg,#0d1a2e,#111827);
                border:1px solid #1e3a5f; border-radius:16px; padding:2.5rem;
                text-align:center; margin-top:1rem;'>
      <div style='font-size:3rem; margin-bottom:0.8rem;'>📊</div>
      <div style='font-family:"DM Serif Display",serif; font-size:1.6rem;
                  color:#e2e8f0; margin-bottom:0.5rem;'>
        Configure &amp; Launch Your Prediction
      </div>
      <div style='color:#475569; font-size:0.85rem; max-width:480px; margin:auto;'>
        Select a stock, adjust the date range and model parameters in the sidebar,
        then hit <strong style="color:#38bdf8">Run Prediction</strong> to train the LSTM
        and visualise results.
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ─── Data Loading ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📡 Loading Market Data</div>', unsafe_allow_html=True)
with st.spinner(f"Fetching {ticker} from Yahoo Finance…"):
    data = load_data(ticker, str(start_date), str(end_date))

if data.empty or len(data) < window + 50:
    st.error(f"⚠️  Not enough data for **{ticker}**. Try a different ticker or wider date range.")
    st.stop()

close_col = "Close"
if isinstance(data.columns, pd.MultiIndex):
    close_col = [c for c in data.columns if "Close" in str(c)][0]

close = data[close_col].squeeze()

# ─── Metrics Row ─────────────────────────────────────────────────────────────
latest    = float(close.iloc[-1])
prev      = float(close.iloc[-2])
chg       = latest - prev
chg_pct   = chg / prev * 100
high_52   = float(close.rolling(252).max().iloc[-1])
low_52    = float(close.rolling(252).min().iloc[-1])
avg_vol   = int(data["Volume"].mean()) if "Volume" in data.columns else 0

delta_cls = "delta-up" if chg >= 0 else "delta-down"
delta_sym = "▲" if chg >= 0 else "▼"

c1, c2, c3, c4, c5 = st.columns(5)
cards = [
    (c1, "Latest Close",   f"${latest:,.2f}",
     f'<span class="{delta_cls}">{delta_sym} {abs(chg_pct):.2f}%</span>'),
    (c2, "52W High",       f"${high_52:,.2f}", ""),
    (c3, "52W Low",        f"${low_52:,.2f}",  ""),
    (c4, "Data Points",    f"{len(data):,}",   ""),
    (c5, "Avg Volume",     f"{avg_vol/1e6:.1f}M" if avg_vol else "N/A", ""),
]
for col, label, val, delta in cards:
    with col:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{val}</div>
          <div class="metric-delta">{delta}</div>
        </div>""", unsafe_allow_html=True)

# ─── Raw Price Chart ──────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📈 Historical Close Price</div>', unsafe_allow_html=True)
fig, ax = styled_fig()
dates = pd.to_datetime(data["Date"]) if "Date" in data.columns else data.index
ax.plot(dates, close, color="#38bdf8", linewidth=1.2, label="Close Price")
ax.fill_between(dates, close, alpha=0.08, color="#38bdf8")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlabel("Year"); ax.set_ylabel("Price (USD)")
ax.legend(fontsize=8)
st.pyplot(fig, use_container_width=True)
plt.close()

# ─── Moving Averages ──────────────────────────────────────────────────────────
st.markdown('<div class="section-header">〰️ Moving Averages</div>', unsafe_allow_html=True)
ma100 = close.rolling(100).mean()
ma200 = close.rolling(200).mean()

fig, ax = styled_fig()
ax.plot(dates, close,  color="#38bdf8", linewidth=1,   alpha=0.6, label="Close")
ax.plot(dates, ma100,  color="#f472b6", linewidth=1.5, label="MA 100")
ax.plot(dates, ma200,  color="#818cf8", linewidth=1.5, label="MA 200")
ax.fill_between(dates, ma100, ma200,
                where=(ma100 > ma200), alpha=0.07, color="#34d399", label="Bullish zone")
ax.fill_between(dates, ma100, ma200,
                where=(ma100 < ma200), alpha=0.07, color="#f87171", label="Bearish zone")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlabel("Year"); ax.set_ylabel("Price (USD)")
ax.legend(fontsize=8)
st.pyplot(fig, use_container_width=True)
plt.close()

# ─── Training ─────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🧠 Training LSTM Model</div>', unsafe_allow_html=True)

data_clean   = pd.DataFrame(close).dropna()
split_idx    = int(len(data_clean) * train_split)
data_train   = data_clean.iloc[:split_idx]
data_test    = data_clean.iloc[split_idx:]

scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(data_train)

X_train, y_train = make_sequences(train_scaled, window)

MODEL_PATH = f"/tmp/stock_model_{ticker}.keras"

col_info, col_prog = st.columns([2, 3])
with col_info:
    st.markdown(f"""
    <div style='background:#0d1526; border:1px solid #1e3a5f; border-radius:10px; padding:1rem;
                font-family:"Space Mono",monospace; font-size:0.72rem; color:#94a3b8; line-height:2;'>
      <b style='color:#38bdf8'>Ticker</b>      : {ticker}<br>
      <b style='color:#38bdf8'>Train rows</b>  : {len(X_train):,}<br>
      <b style='color:#38bdf8'>Window</b>       : {window} days<br>
      <b style='color:#38bdf8'>Epochs</b>       : {epochs}<br>
      <b style='color:#38bdf8'>Batch</b>        : {batch_size}<br>
      <b style='color:#38bdf8'>Architecture</b>: 4 × LSTM + Dropout
    </div>
    """, unsafe_allow_html=True)

with col_prog:
    prog_bar   = st.progress(0)
    epoch_disp = st.empty()
    loss_disp  = st.empty()

    class StreamlitCallback:
        def on_epoch_end(self, epoch, logs=None):
            pct = (epoch + 1) / epochs
            prog_bar.progress(pct)
            epoch_disp.markdown(
                f'<p style="font-family:\'Space Mono\',monospace; font-size:0.72rem; color:#38bdf8;">'
                f'Epoch {epoch+1}/{epochs}</p>', unsafe_allow_html=True)
            if logs:
                loss_disp.markdown(
                    f'<p style="font-family:\'Space Mono\',monospace; font-size:0.7rem; color:#64748b;">'
                    f'Loss: {logs.get("loss", 0):.6f}</p>', unsafe_allow_html=True)

    from keras.callbacks import LambdaCallback
    cb = LambdaCallback(
        on_epoch_end=lambda epoch, logs: StreamlitCallback().on_epoch_end(epoch, logs)
    )

    model = build_model((X_train.shape[1], 1))
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        callbacks=[cb],
    )
    model.save(MODEL_PATH)
    prog_bar.progress(1.0)

st.success("✅  Model trained and saved successfully!")

# ─── Loss Plot ────────────────────────────────────────────────────────────────
fig, ax = styled_fig()
ax.plot(history.history["loss"], color="#818cf8", linewidth=1.5)
ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
ax.set_title("Training Loss", color="#94a3b8", fontsize=10)
st.pyplot(fig, use_container_width=True)
plt.close()

# ─── Prediction ───────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">🔮 Predictions vs Actuals</div>', unsafe_allow_html=True)

past_100   = data_train.tail(window)
test_full  = pd.concat([past_100, data_test], ignore_index=True)
test_scaled = scaler.transform(test_full)

X_test, y_test = make_sequences(test_scaled, window)

y_pred  = model.predict(X_test, verbose=0)
scale   = 1 / scaler.scale_[0]
y_pred  = y_pred.flatten() * scale
y_true  = y_test * scale

# Metrics
mse  = float(np.mean((y_pred - y_true) ** 2))
rmse = float(np.sqrt(mse))
mae  = float(np.mean(np.abs(y_pred - y_true)))
mape = float(np.mean(np.abs((y_pred - y_true) / (y_true + 1e-8))) * 100)
r2   = float(1 - np.sum((y_true - y_pred)**2) / np.sum((y_true - np.mean(y_true))**2))

m1, m2, m3, m4, m5 = st.columns(5)
for col, label, val, clr in [
    (m1, "RMSE",   f"${rmse:.2f}",   "#f472b6"),
    (m2, "MAE",    f"${mae:.2f}",    "#818cf8"),
    (m3, "MAPE",   f"{mape:.2f}%",   "#fb923c"),
    (m4, "R²",     f"{r2:.4f}",      "#34d399"),
    (m5, "MSE",    f"{mse:.2f}",     "#38bdf8"),
]:
    with col:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value" style="color:{clr}; font-size:1.4rem;">{val}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

fig, ax = styled_fig()
ax.plot(y_true,  color="#34d399", linewidth=1.4, label="Actual Price",    alpha=0.9)
ax.plot(y_pred,  color="#f472b6", linewidth=1.4, label="Predicted Price", alpha=0.9, linestyle="--")
ax.fill_between(range(len(y_true)), y_true, y_pred,
                alpha=0.06, color="#f472b6", label="Error band")
ax.set_xlabel("Days (test set)"); ax.set_ylabel("Price (USD)")
ax.legend(fontsize=8)
ax.set_title(f"{ticker} — LSTM Prediction", color="#94a3b8", fontsize=10)
st.pyplot(fig, use_container_width=True)
plt.close()

# ─── Scatter: Actual vs Predicted ─────────────────────────────────────────────
fig, ax = styled_fig()
ax.scatter(y_true, y_pred, color="#818cf8", alpha=0.4, s=10, label="Points")
mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
ax.plot([mn, mx], [mn, mx], color="#38bdf8", linewidth=1.5, linestyle="--", label="Perfect fit")
ax.set_xlabel("Actual Price"); ax.set_ylabel("Predicted Price")
ax.set_title("Actual vs Predicted (Scatter)", color="#94a3b8", fontsize=10)
ax.legend(fontsize=8)
st.pyplot(fig, use_container_width=True)
plt.close()

# ─── Residuals ────────────────────────────────────────────────────────────────
residuals = y_true - y_pred
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4),
                                facecolor="#0d1526")
for a in [ax1, ax2]:
    a.set_facecolor("#0d1526"); a.grid(True, linestyle="--", alpha=0.3, color="#1e2d4a")
    a.tick_params(colors="#475569"); a.spines[:].set_edgecolor("#1e3a5f")

ax1.plot(residuals, color="#fb923c", linewidth=0.9, alpha=0.8)
ax1.axhline(0, color="#64748b", linewidth=0.8, linestyle="--")
ax1.set_title("Residuals over Time", color="#94a3b8", fontsize=10)
ax1.set_xlabel("Day"); ax1.set_ylabel("Error (USD)")

ax2.hist(residuals, bins=40, color="#818cf8", alpha=0.7, edgecolor="#0d1526")
ax2.set_title("Residual Distribution", color="#94a3b8", fontsize=10)
ax2.set_xlabel("Error (USD)"); ax2.set_ylabel("Count")

plt.tight_layout(pad=1.5)
st.pyplot(fig, use_container_width=True)
plt.close()

# ─── Model Summary ────────────────────────────────────────────────────────────
with st.expander("🔬 Model Architecture Details"):
    import io
    buf = io.StringIO()
    model.summary(print_fn=lambda x: buf.write(x + "\n"))
    summary_str = buf.getvalue()
    st.code(summary_str, language="text")

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(f"""
<div style='text-align:center; font-family:"Space Mono",monospace; font-size:0.6rem;
            color:#2d3f5a; padding:0.5rem 0 1rem;'>
  StockSight &nbsp;·&nbsp; LSTM Stock Prediction &nbsp;·&nbsp;
  Ticker: <span style='color:#38bdf8'>{ticker}</span> &nbsp;·&nbsp;
  {epochs} epochs &nbsp;·&nbsp; window={window} days
</div>
""", unsafe_allow_html=True)
