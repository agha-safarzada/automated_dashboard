import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

INPUT_CSV = "mrts_clean.csv"
OUTPUT_CSV = "recommendations.csv"


def clean_numeric(df: pd.DataFrame) -> pd.DataFrame:

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(0)
    return df

def rule_based_text(mom_pct: float) -> str:
    """
    Simple rule-based recommendation based on MoM % change.
    """
    if np.isnan(mom_pct):
        return "Insufficient data - monitor performance."
    if mom_pct <= -0.10:
        return "Sales dropped >10% MoM - recommend targeted promotions or discount campaigns."
    if mom_pct >= 0.15:
        return "Sales grew >15% MoM - consider increasing stock or expanding this segment."
    return "Stable performance - maintain current strategy and keep monitoring."

def ml_based_text(prob_high: float, ml_class: str) -> str:
    """
    Text based on ML prediction: high vs low performer.
    """
    if ml_class == "High":
        return f"High-performing segment (p_high={prob_high:.2f}) - prioritize investment and marketing."
    else:
        return f"Low-performing segment (p_high={prob_high:.2f}) - review assortment and operational efficiency."



print("[INFO] Loading data...")
df = pd.read_csv(INPUT_CSV, parse_dates=["Date"])


df = df[["Date", "Business_Category", "Sales_Million_USD"]]


df = df.groupby(["Date", "Business_Category"], as_index=False)["Sales_Million_USD"].sum()


df = df.sort_values(["Business_Category", "Date"])


print("[INFO] Computing MoM features...")


df["Sales_prev"] = df.groupby("Business_Category")["Sales_Million_USD"].shift(1)

df["MoM_pct"] = np.where(
    df["Sales_prev"].isna() | (df["Sales_prev"] == 0),
    np.nan,
    (df["Sales_Million_USD"] - df["Sales_prev"]) / df["Sales_prev"]
)


df = df.sort_values(["Business_Category", "Date"])
df["Rolling_12m_sales"] = (
    df.groupby("Business_Category")["Sales_Million_USD"]
      .transform(lambda s: s.rolling(window=12, min_periods=3).sum())
)

# ----------------- BUILDING TRAINING SET ----------------- #

df_model = df.dropna(subset=["Rolling_12m_sales"]).copy()
if df_model.empty:
    raise RuntimeError("Not enough history to compute rolling 12m sales for labeling. Check your data length.")

# high performer if 12m sales > 75th percentile
q75 = df_model["Rolling_12m_sales"].quantile(0.75)
df_model["High_Perf_Label"] = (df_model["Rolling_12m_sales"] > q75).astype(int)

feature_cols = ["Sales_Million_USD", "MoM_pct"]

df_model = clean_numeric(df_model)

X = df_model[feature_cols]
y = df_model["High_Perf_Label"]

# ----------------- TRAIN RANDOM FOREST ----------------- #

print("[INFO] Training RandomForest classifier...")

clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    random_state=42
)
clf.fit(X, y)

# ----------------- LATEST MONTH PER CATEGORY ----------------- #

print("[INFO] Building latest-month recommendation set...")

latest_date = df["Date"].max()
all_dates_sorted = np.sort(df["Date"].unique())

if len(all_dates_sorted) < 2:
    raise RuntimeError("Not enough months to compute MoM. Need at least 2 unique dates.")

prev_date = all_dates_sorted[-2]

latest = df[df["Date"] == latest_date].copy()


latest = latest.merge(
    df.loc[df["Date"] == prev_date, ["Business_Category", "Sales_Million_USD"]]
      .rename(columns={"Sales_Million_USD": "Sales_prev_month"}),
    on="Business_Category",
    how="left"
)

latest["MoM_pct"] = np.where(
    latest["Sales_prev_month"].isna() | (latest["Sales_prev_month"] == 0),
    np.nan,
    (latest["Sales_Million_USD"] - latest["Sales_prev_month"]) / latest["Sales_prev_month"]
)

latest = clean_numeric(latest)


X_latest = latest[feature_cols]
proba_high = clf.predict_proba(X_latest)[:, 1]
cls = np.where(proba_high >= 0.5, "High", "Low")

latest["High_Perf_Prob"] = proba_high
latest["ML_Perf_Class"] = cls

# ----------------- TEXT RECOMMENDATIONS ----------------- #

print("[INFO] Generating recommendation text...")

latest["MoM_pct_display"] = latest["MoM_pct"] * 100.0

latest["Rule_Recommendation"] = latest["MoM_pct"].apply(rule_based_text)
latest["ML_Recommendation"]   = latest.apply(
    lambda row: ml_based_text(row["High_Perf_Prob"], row["ML_Perf_Class"]), axis=1
)

def final_line(row):
    seg = row["Business_Category"]
    sales = row["Sales_Million_USD"]
    mom = row["MoM_pct_display"]
    rule = row["Rule_Recommendation"]
    ml = row["ML_Recommendation"]
    return (
        f"{seg}: last month sales = {sales:,.0f} (units as in source), "
        f"MoM change = {mom:+.1f}%. {rule} {ml}"
    )

latest["Final_Recommendation"] = latest.apply(final_line, axis=1)

# ----------------- EXPORT ----------------- #

output_cols = [
    "Date",
    "Business_Category",
    "Sales_Million_USD",
    "MoM_pct",
    "High_Perf_Prob",
    "ML_Perf_Class",
    "Rule_Recommendation",
    "ML_Recommendation",
    "Final_Recommendation"
]

out = latest[output_cols].sort_values("Sales_Million_USD", ascending=False)

out.to_csv(OUTPUT_CSV, index=False)
print(f"[OK] Wrote recommendations to {OUTPUT_CSV}")
print("[SAMPLE]")
print(out[["Business_Category", "Final_Recommendation"]].head(10).to_string(index=False))
