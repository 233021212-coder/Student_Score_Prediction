import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
df = pd.read_csv("data/raw/train.csv")

# Create reports folder
os.makedirs("reports", exist_ok=True)

# First 5 rows
print("\nFirst 5 Rows:")
print(df.head())

#Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe(include="all"))


if "exam_score" in df.columns:

    print("\nExam Score Summary:")
    print(df["exam_score"].describe())

    
    plt.figure(figsize=(8, 5))
    sns.histplot(df["exam_score"], kde=True)
    plt.title("Distribution of Student Exam Scores")
    plt.xlabel("Exam Score")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("reports/score_distribution.png")
    plt.show()

else:
    print("\nERROR: exam_score column was not found.")

# Correlation between numerical features
numeric_df = df.select_dtypes(include=np.number).drop(
    columns=["id"],
    errors="ignore"
)

plt.figure(figsize=(12, 8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)
plt.title("Correlation Between Numerical Features")
plt.tight_layout()
plt.savefig("reports/correlation.png")
plt.show()

print("\nEDA completed successfully!")
