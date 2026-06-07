import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv(r"D:\Unemployment in India.csv")

# Clean Column Names
df.columns = df.columns.str.strip()

# Convert Date Column
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

# Check Missing Values
print("Missing Values:")
print(df.isnull().sum())

# Remove Missing Values
df.dropna(inplace=True)

# Dataset Information
print("\nDataset Shape:", df.shape)
print(df.head())

# Basic Statistics
print("\nStatistical Summary:")
print(df.describe())

# Average Unemployment Rate by Region
region_unemployment = (
    df.groupby("Region")["Estimated Unemployment Rate (%)"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage Unemployment Rate by Region:")
print(region_unemployment)

# Unemployment Trend Over Time
monthly_unemployment = (
    df.groupby("Date")["Estimated Unemployment Rate (%)"]
    .mean()
)

plt.figure(figsize=(12, 6))
plt.plot(monthly_unemployment.index,
         monthly_unemployment.values)
plt.title("Average Unemployment Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.grid(True)
plt.show()

# Top 10 Regions by Average Unemployment Rate
plt.figure(figsize=(12, 6))
region_unemployment.head(10).plot(kind="bar")
plt.title("Top 10 Regions by Average Unemployment Rate")
plt.xlabel("Region")
plt.ylabel("Unemployment Rate (%)")
plt.show()

# Area-wise Unemployment Analysis
area_unemployment = (
    df.groupby("Area")["Estimated Unemployment Rate (%)"]
    .mean()
)

plt.figure(figsize=(6, 5))
area_unemployment.plot(kind="bar")
plt.title("Urban vs Rural Unemployment Rate")
plt.ylabel("Unemployment Rate (%)")
plt.show()

# Covid-19 Impact Analysis
covid_data = df[df["Date"] >= "2020-03-01"]

covid_trend = (
    covid_data.groupby("Date")["Estimated Unemployment Rate (%)"]
    .mean()
)

plt.figure(figsize=(12, 6))
plt.plot(covid_trend.index,
         covid_trend.values)
plt.title("Covid-19 Impact on Unemployment")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.grid(True)
plt.show()

# Monthly Seasonal Trend
df["Month"] = df["Date"].dt.month

monthly_pattern = (
    df.groupby("Month")["Estimated Unemployment Rate (%)"]
    .mean()
)

plt.figure(figsize=(10, 5))
monthly_pattern.plot(kind="bar")
plt.title("Monthly Seasonal Unemployment Trend")
plt.xlabel("Month")
plt.ylabel("Average Unemployment Rate (%)")
plt.show()

# Correlation Analysis
correlation = df[
    [
        "Estimated Unemployment Rate (%)",
        "Estimated Employed",
        "Estimated Labour Participation Rate (%)"
    ]
].corr()

print("\nCorrelation Matrix:")
print(correlation)