# Analyzing Data with Pandas and Visualizing Results with Matplotlib

# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ---------------------------
# Task 1: Load and Explore the Dataset
# ---------------------------

try:
    # Load Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to Pandas DataFrame

    # Display first 5 rows
    print("First 5 rows of the dataset:")
    print(df.head())

    # Check dataset info
    print("\nDataset Information:")
    print(df.info())

    # Check for missing values
    print("\nMissing Values per Column:")
    print(df.isnull().sum())

    # Clean dataset (fill missing values if any)
    df = df.fillna(df.mean(numeric_only=True))

except FileNotFoundError:
    print("Error: Dataset not found. Please check the file path.")
except Exception as e:
    print(f"Unexpected error: {e}")

# ---------------------------
# Task 2: Basic Data Analysis
# ---------------------------

# Summary statistics
print("\nSummary Statistics:")
print(df.describe())

# Group by species and compute mean
grouped = df.groupby("target").mean()
print("\nMean values grouped by species (target):")
print(grouped)

# Replace numeric target with species name for clarity
df["species"] = df["target"].map(dict(zip(range(3), iris.target_names)))

# Observations
print("\nObservations:")
print("1. Setosa flowers generally have smaller petal lengths compared to Versicolor and Virginica.")
print("2. Virginica flowers tend to have the largest sepal and petal dimensions.")
print("3. The dataset is clean, with no missing values.")

# ---------------------------
# Task 3: Data Visualization
# ---------------------------

# Line Chart (Sepal length trend across samples)
plt.figure(figsize=(10, 5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
plt.title("Line Chart: Sepal Length Trend")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# Bar Chart (Average petal length per species)
plt.figure(figsize=(8, 5))
sns.barplot(x="species", y="petal length (cm)", data=df, palette="viridis")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# Histogram (Distribution of sepal width)
plt.figure(figsize=(8, 5))
plt.hist(df["sepal width (cm)"], bins=15, color="orange", edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# Scatter Plot (Sepal length vs Petal length)
plt.figure(figsize=(8, 5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="Set2")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()