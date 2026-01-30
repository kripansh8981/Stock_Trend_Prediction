import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import streamlit as st
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Stock Trend Prediction",
    layout="wide"
)

# ------------------ SIDEBAR ------------------
st.sidebar.title("⚙️ Settings")

ticker = st.sidebar.text_input("Stock Ticker", "AAPL")
start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2010-01-01"))
end_date = st.sidebar.date_input("End Date", pd.to_datetime("today"))

ma1 = st.sidebar.slider("Moving Average 1", 20, 200, 100)
ma2 = st.sidebar.slider("Moving Average 2", 50, 300, 200)

future_days = st.sidebar.slider("Future Days Prediction", 1, 7, 3)


# ------------------ TITLE ------------------
st.title("📈 Stock Price Prediction using LSTM")
st.markdown("Predict stock prices using historical data and deep learning")

# ------------------ DATA LOAD ------------------
df = yf.download(ticker, start=start_date, end=end_date)

if df.empty or len(df) < 200:
    st.error("Not enough data. Try another stock or date range.")
    st.stop()

# ------------------ DATA INFO ------------------
st.subheader("📊 Stock Data Summary")
st.write(df.describe())

# ------------------ PRICE PLOT ------------------
st.subheader("📉 Closing Price & Moving Averages")

ma_1 = df.Close.rolling(ma1).mean()
ma_2 = df.Close.rolling(ma2).mean()

fig = plt.figure(figsize=(14,6))
plt.plot(df.Close, label="Close Price")
plt.plot(ma_1, label=f"MA {ma1}")
plt.plot(ma_2, label=f"MA {ma2}")
plt.legend()
plt.grid(True)
st.pyplot(fig)

# ------------------ DATA PREP ------------------
data = df[['Close']]
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data)

# ------------------ LOAD MODEL ------------------
model = load_model("keras_model.h5")

# ------------------ TEST DATA ------------------
test_data = scaled_data[int(len(scaled_data)*0.7)-100:]
x_test = []

for i in range(100, len(test_data)):
    x_test.append(test_data[i-100:i])

x_test = np.array(x_test)

# ------------------ PREDICTION ------------------
predicted = model.predict(x_test)
predicted_prices = scaler.inverse_transform(predicted)
actual_prices = df.Close[int(len(df)*0.7):].values

# ------------------ RESULT PLOT ------------------
st.subheader("🔍 Actual vs Predicted Prices")

fig2 = plt.figure(figsize=(14,6))
plt.plot(actual_prices, label="Actual Price")
plt.plot(predicted_prices, label="Predicted Price")
plt.legend()
plt.grid(True)
st.pyplot(fig2)

# ------------------ FUTURE PREDICTION ------------------
st.subheader(f"🔮 Future {future_days}-Day Prediction")

last_100 = scaled_data[-100:]
future_predictions = []

for _ in range(future_days):
    next_pred = model.predict(last_100.reshape(1,100,1))
    future_predictions.append(next_pred[0,0])
    last_100 = np.append(last_100[1:], next_pred)

future_predictions = scaler.inverse_transform(
    np.array(future_predictions).reshape(-1,1)
)

future_df = pd.DataFrame({
    "Day": range(1, future_days+1),
    "Predicted Price": future_predictions.flatten()
})

st.table(future_df)

# ------------------ FUTURE PREDICTION GRAPH ------------------
st.subheader("📈 Future Stock Price Trend (Graph)")

fig3 = plt.figure(figsize=(12,6))
plt.plot(
    range(1, future_days + 1),
    future_predictions.flatten(),
    marker='o',
    linestyle='--',
    color='green',
    label='Future Predicted Price'
)

plt.xlabel("Future Days")
plt.ylabel("Predicted Closing Price")
plt.title("Future Stock Price Prediction")
plt.legend()
plt.grid(True)

st.pyplot(fig3)

# ------------------ DISCLAIMER ------------------
st.warning(
    "⚠️ This project is for educational purposes only. "
    "Stock market predictions are uncertain and not financial advice."
)
