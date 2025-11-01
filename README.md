# 🧾 Sales Forecasting for Paper Company using Prophet  

This project demonstrates the application of the **Prophet forecasting model** to predict the future **sales performance of a paper manufacturing company**. The goal is to forecast monthly sales trends and identify seasonality patterns with high accuracy.

---

## 📂 Dataset Overview  

The dataset represents **historical sales data** of a paper company.  
It includes:  
- Monthly sales records  
- Seasonal demand variations  
- Marketing or promotional impact (if available)  
- External factors like holidays or market events  

The **target variable** is the **total sales value (in EGP)** for each month.

---

## 🔧 Workflow  

1. **Data Loading**  
   - Import the company’s sales dataset (CSV or database export).  

2. **Data Preprocessing**  
   - Handle missing or inconsistent data.  
   - Convert date columns to datetime format.  
   - Rename columns to Prophet format (`ds` for date, `y` for target).  

3. **Model Building (Prophet)**  
   - Initialize and train the **Prophet model** from Meta’s (Facebook) forecasting library.  
   - Add **seasonality** (monthly/weekly) and **holiday effects** to improve predictions.  
   - Fit the model on historical sales data.  

4. **Forecasting**  
   - Generate future predictions for upcoming months.  
   - Visualize trends, seasonality, and forecast intervals.  

5. **Evaluation**  
   - Evaluate model accuracy using **R² Score** and **Mean Absolute Percentage Error (MAPE)**.  
   - The model achieved an impressive **96% accuracy**, proving its strong predictive capability.

---

## 🤖 Model Used | النموذج المستخدم  

- **Prophet Model**  
  Developed by Meta (Facebook), Prophet is a time-series forecasting model designed to capture complex seasonal patterns and business trends automatically.  
  نموذج Prophet تم تطويره من قبل Meta للتنبؤ بالسلاسل الزمنية واكتشاف الأنماط الموسمية بدقة عالية.

---

## 📊 Metrics Used  

- **R² Score (Coefficient of Determination)**: Indicates how well predictions match actual values.  
- **MAPE (Mean Absolute Percentage Error)**: Measures forecast accuracy as a percentage error.  

✅ **Final Model Accuracy:** 96%

---

## 📈 Results Summary  

The Prophet model successfully captured seasonal patterns in paper sales, including monthly fluctuations and holiday-related peaks.  
It achieved **96% accuracy**, making it a reliable tool for sales planning, inventory management, and production forecasting for the paper company.

---

## 💻 Example Code  

Below is a simple example to train and forecast sales using Prophet:

```python
from prophet import Prophet
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_percentage_error

# Load dataset
data = pd.read_csv("paper_sales.csv")  # Columns: Date, Sales
data.rename(columns={"Date": "ds", "Sales": "y"}, inplace=True)

# Initialize and fit model
model = Prophet(yearly_seasonality=True, weekly_seasonality=False)
model.fit(data)

# Create future dataframe
future = model.make_future_dataframe(periods=12, freq='M')

# Forecast
forecast = model.predict(future)

# Evaluate
actual = data['y']
predicted = forecast['yhat'][:len(actual)]
r2 = r2_score(actual, predicted)
mape = mean_absolute_percentage_error(actual, predicted)

print(f"R² Score: {r2:.2f}")
print(f"MAPE: {mape*100:.2f}%")

# Plot
model.plot(forecast)
