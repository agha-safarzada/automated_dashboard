import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


df = pd.read_csv("mrts_clean.csv", parse_dates=["Date"])
monthly = df.groupby("Date", as_index=False)["Sales_Million_USD"].sum()

series = monthly.set_index("Date")["Sales_Million_USD"].asfreq("M")
series = series.interpolate(limit_direction="both")


model = SARIMAX(
    series,
    order=(1,1,1),
    seasonal_order=(1,1,1,12),
    enforce_stationarity=False,
    enforce_invertibility=False
)
fit = model.fit(disp=False)

# ---- FORECAST NEXT 12 MONTHS ----
steps = 12
f = fit.get_forecast(steps=steps)
pred = f.predicted_mean
ci = f.conf_int()

future_idx = pd.date_range(series.index.max() + pd.offsets.MonthEnd(1),
                           periods=steps, freq="M")

forecast = pd.DataFrame({
    "ds": future_idx,
    "yhat": pred.values,
    "yhat_lower": ci.iloc[:, 0].values,
    "yhat_upper": ci.iloc[:, 1].values
})

forecast.to_csv("forecast_sales.csv", index=False)

print(forecast)
