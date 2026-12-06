"""
ISM2411 Capstone - Shipping & Delivery Analysis
Author: Toghrul Guliyev
Date:   December 6, 2026

Business Questions:
  1. Which carrier keeps its delivery promises best, and which one worst?
  2. What do late deliveries cost the company: which carriers refund the
     freight when they are late, and how much do we lose to the ones that don't?
  3. Is a carrier's on-time performance the same at every distribution center,
     or does it depend on the warehouse?
  4. Is there a seasonal pattern in late deliveries across 2025?

AI Disclosure: Used Claude (AI) to help write the cleaning and analysis code,the video script
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Make sure the charts folder exists so savefig never fails on a fresh download
os.makedirs("charts", exist_ok=True)

BLUE = "#257de0"     # main bar color
ORANGE = "#f47230"   # highlight color for the worst performer
GRAY = "#9c9c9c"

# -- 1. LOAD ------------------------------------------------------------------
DATA_FILE = "data/capstone_shipments.csv"   # <- your dataset's file
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# Data quality issues observed before cleaning (M13):
#   - Column names have spaces and capitals ("Ship Date", "Freight Cost")
#   - Ship Date: 19 blanks, junk text (TBD, unknown, pending, 00/00/0000),
#     impossible dates (2025-02-30, 2025-13-01), and some real dates typed
#     another way ("01/11/2025", "January 6 2025")
#   - Order Value and Freight Cost stored as text with "$" and ","
#   - 316 negative freight costs ("-$59.01") - 312 of them on late shipments,
#     so they are freight refunds the carrier gave us for a late delivery
#   - Carrier has 26 spellings of 4 carriers: wrong capitals, extra spaces,
#     plus misspellings "Costal Express" and "gulf  parcel" (double space)
#   - Warehouse: 126 blanks; Actual Days: 99 blanks
#   - 40 exact duplicate rows
#   - describe() shows Units of 9999 (placeholder) and 0 (impossible: you
#     cannot ship an order with zero units but a positive order value)

# -- 2. CLEAN -----------------------------------------------------------------
# Document every decision with a comment explaining WHY.

# Standardize column names
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicates first
# Reason: a duplicate row is the same shipment entered twice; keeping it
# would double-count that shipment's cost and its late/on-time result.
df = df.drop_duplicates()

# Parse ship_date. Try the standard format first, then rescue the dates that
# were typed another way. Junk text and impossible dates become NaT.
d1 = pd.to_datetime(df["ship_date"], format="%Y-%m-%d", errors="coerce")
d2 = pd.to_datetime(df["ship_date"], format="%m/%d/%Y", errors="coerce")
d3 = pd.to_datetime(df["ship_date"], format="%B %d %Y", errors="coerce")
df["ship_date"] = d1.fillna(d2).fillna(d3)

# Drop rows whose date could not be recovered
# Reason: Question 4 needs the month; the rows are a tiny share of the data.
df = df.dropna(subset=["ship_date"])

# Fix money columns: strip "$" and ",", convert to float.
# The minus sign is kept, so "-$45.00" becomes -45.0
for col in ["order_value", "freight_cost"]:
    df[col] = df[col].str.replace("$", "", regex=False)
    df[col] = df[col].str.replace(",", "", regex=False).astype(float)

# Negative freight cost = the carrier refunded the freight for a late delivery.
# Reason: we keep these rows (they are the core of Question 2) but flag them,
# because averaging them with normal charges would make a carrier look cheap.
df["is_refund"] = df["freight_cost"] < 0
df["refund_amount"] = df["freight_cost"].where(df["is_refund"], 0).abs()

# Fix carrier typos: case and spaces first, then the misspellings
# that value_counts() shows
df["carrier"] = df["carrier"].str.strip().str.title()
df["carrier"] = df["carrier"].str.replace(r"\s+", " ", regex=True)  # "Gulf  Parcel"
df["carrier"] = df["carrier"].replace({"Costal Express": "Coastal Express"})
print(df["carrier"].value_counts())   # should now be exactly 4 carriers

# Fill missing warehouse with "Unknown"
# Reason: the carrier, cost and delivery days are still valid, so dropping
# 126 shipments would throw away good data. Unknown is excluded only from
# the warehouse comparison (Question 3).
df["warehouse"] = df["warehouse"].fillna("Unknown")

# Drop rows with missing actual_days
# Reason: without the actual delivery time we cannot say whether the
# promise was kept, and every question depends on that. Guessing with the
# median would invent on-time results that never happened.
df = df.dropna(subset=["actual_days"])

# Remove impossible values that describe() reveals
# Reason: 9999 units is a placeholder someone typed, and 0 units with a
# positive order value is not a real shipment.
df = df[(df["units"] > 0) & (df["units"] != 9999)]

print("Clean shape:", df.shape)

# -- 3. DERIVED COLUMNS -------------------------------------------------------
df["days_late"] = (df["actual_days"] - df["promised_days"]).clip(lower=0)
df["is_late"] = df["actual_days"] > df["promised_days"]
df["month"] = df["ship_date"].dt.month
df["quarter"] = df["ship_date"].dt.quarter

# -- 4. DESCRIPTIVE SUMMARY ---------------------------------------------------
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nShipments by carrier:")
print(df["carrier"].value_counts())
print(f"\nOverall on-time rate: {1 - df['is_late'].mean():.1%}")

# -- 5. BUSINESS QUESTION 1 ---------------------------------------------------
# Which carrier keeps its delivery promises best, and which one worst?
q1 = (df.groupby("carrier")
        .agg(shipments=("is_late", "size"),
             late_rate=("is_late", "mean"),
             avg_days_late=("days_late", lambda s: s[s > 0].mean()))
        .sort_values("late_rate"))
q1["on_time_rate"] = 1 - q1["late_rate"]
print("\nQ1 - On-time rate by carrier:")
print(q1)

colors = [ORANGE if c == q1["on_time_rate"].idxmin() else BLUE for c in q1.index]
plt.figure(figsize=(8, 5))
bars = plt.bar(q1.index, q1["on_time_rate"] * 100, color=colors, width=0.6)
for b, v in zip(bars, q1["on_time_rate"]):
    plt.text(b.get_x() + b.get_width() / 2, v * 100 + 1, f"{v:.0%}",
             ha="center", fontsize=11)
plt.title("On-Time Delivery Rate by Carrier (2025)")
plt.xlabel("Carrier")
plt.ylabel("Shipments delivered on time (%)")
plt.ylim(0, 105)
sns.despine()
plt.tight_layout()
plt.savefig("charts/q1_on_time_by_carrier.png", dpi=150, bbox_inches="tight")
plt.show()
worst = q1.index[-1]
best = q1.index[0]
# Finding: {best} delivers on time most often and {worst} least often
# (exact rates printed above).
print(f"Finding Q1: {best} is on time {q1.loc[best, 'on_time_rate']:.0%} of the "
      f"time vs {q1.loc[worst, 'on_time_rate']:.0%} for {worst}.")

# -- 6. BUSINESS QUESTION 2 ---------------------------------------------------
# What do late deliveries cost us? For each carrier: how much freight did we
# pay on late shipments, and how much did the carrier refund?
late = df[df["is_late"]]
q2 = pd.DataFrame({
    "late_shipments": late.groupby("carrier").size(),
    "refunded_to_us": late.groupby("carrier")["refund_amount"].sum(),
    "paid_not_refunded": late[~late["is_refund"]].groupby("carrier")["freight_cost"].sum(),
}).fillna(0)
q2["refund_rate"] = late.groupby("carrier")["is_refund"].mean()
q2["avg_freight"] = df[~df["is_refund"]].groupby("carrier")["freight_cost"].mean()
q2 = q2.loc[q1.index]   # same carrier order as Question 1
print("\nQ2 - Late shipments: refunds vs freight we paid anyway:")
print(q2.round(2))

x = range(len(q2))
w = 0.38
plt.figure(figsize=(9, 5))
b1 = plt.bar([i - w / 2 for i in x], q2["refunded_to_us"], width=w,
             color=BLUE, label="Refunded to us by carrier")
b2 = plt.bar([i + w / 2 for i in x], q2["paid_not_refunded"], width=w,
             color=ORANGE, label="Freight paid, never refunded")
for bars in (b1, b2):
    for b in bars:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width() / 2, h + 300, f"${h:,.0f}",
                 ha="center", fontsize=10)
plt.xticks(list(x), q2.index)
plt.title("Freight on Late Shipments: Refunded vs. Lost, by Carrier (2025)")
plt.xlabel("Carrier")
plt.ylabel("Freight on late shipments (US dollars)")
plt.ylim(0, q2[["refunded_to_us", "paid_not_refunded"]].max().max() * 1.15)
plt.legend(frameon=False)
sns.despine()
plt.tight_layout()
plt.savefig("charts/q2_late_freight_refunds.png", dpi=150, bbox_inches="tight")
plt.show()
lost = q2["paid_not_refunded"].sum()
# Finding: two carriers refund every late shipment; the other two refund none,
# so their late deliveries are pure lost freight.
print(f"Finding Q2: Coastal Express and Swift Line refunded "
      f"${q2['refunded_to_us'].sum():,.0f} on late shipments, while Gulf Parcel "
      f"and Blue Route refunded nothing - ${lost:,.0f} paid for late deliveries "
      f"(Gulf Parcel alone: ${q2.loc['Gulf Parcel', 'paid_not_refunded']:,.0f}).")

# -- 7. BUSINESS QUESTION 3 ---------------------------------------------------
# Is a carrier's on-time performance the same at every warehouse?
known = df[df["warehouse"] != "Unknown"]
q3 = known.pivot_table(index="carrier", columns="warehouse",
                       values="is_late", aggfunc="mean")
q3 = (1 - q3) * 100
q3 = q3.loc[q1.index]   # same carrier order as Question 1
print("\nQ3 - On-time rate (%) by carrier and warehouse:")
print(q3.round(1))

plt.figure(figsize=(8, 5))
sns.heatmap(q3, annot=True, fmt=".0f", cmap="Blues", vmin=0, vmax=100,
            linewidths=2, linecolor="white",
            cbar_kws={"label": "On-time rate (%)"})
plt.title("On-Time Rate (%) by Carrier and Warehouse")
plt.xlabel("Warehouse (distribution center)")
plt.ylabel("Carrier")
plt.tight_layout()
plt.savefig("charts/q3_carrier_by_warehouse.png", dpi=150, bbox_inches="tight")
plt.show()
spread = q3.max(axis=1) - q3.min(axis=1)
print("Spread between best and worst warehouse (points):")
print(spread.round(1))
# Finding: see the gap for each carrier printed above

# -- 8. BUSINESS QUESTION 4 ---------------------------------------------------
# Is there a seasonal pattern in late deliveries across 2025?
q4 = df.groupby("month")["is_late"].mean() * 100
avg = df["is_late"].mean() * 100
print("\nQ4 - Late rate (%) by month:")
print(q4.round(1))

months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
plt.figure(figsize=(9, 5))
plt.plot(q4.index, q4.values, color=BLUE, linewidth=2, marker="o", markersize=7)
plt.axhline(avg, color=GRAY, linestyle="--", linewidth=1)
plt.text(12.3, avg, f"Year avg\n{avg:.0f}%", va="center", fontsize=10, color="#555555")
plt.title("Share of Shipments Delivered Late by Month (2025)")
plt.xlabel("Month shipped")
plt.ylabel("Shipments delivered late (%)")
plt.xticks(range(1, 13), months)
plt.ylim(0, max(q4.max() * 1.2, 10))
plt.xlim(0.5, 13.3)
sns.despine()
plt.tight_layout()
plt.savefig("charts/q4_late_rate_by_month.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Finding Q4: worst month is {months[q4.idxmax() - 1]} at {q4.max():.0f}% "
      f"late vs a {avg:.0f}% yearly average.")

# -- 9. SAVE CLEAN DATA -------------------------------------------------------
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
