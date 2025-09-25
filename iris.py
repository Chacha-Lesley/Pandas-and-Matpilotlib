# Data Analysis Assignment: Iris Dataset
# Author: Chacha Lesley
# Date: September 25, 2025

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('default')
sns.set_palette("husl")

print("=" * 60)
print("DATA ANALYSIS ASSIGNMENT - IRIS DATASET")
print("=" * 60)

# ============================================================================
# TASK 1: LOAD AND EXPLORE THE DATASET
# ============================================================================

print("\n" + "=" * 50)
print("TASK 1: LOAD AND EXPLORE THE DATASET")
print("=" * 50)

try:
    # Load the Iris dataset
    iris_data = load_iris()
    
    # Create a pandas DataFrame
    df = pd.DataFrame(data=iris_data.data, columns=iris_data.feature_names)
    df['species'] = iris_data.target
    
    # Map target numbers to species names
    species_names = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
    df['species'] = df['species'].map(species_names)
    
    print("✓ Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
except Exception as e:
    print(f"✗ Error loading dataset: {e}")
    exit()

# Display the first few rows
print("\n1. First 5 rows of the dataset:")
print("-" * 40)
print(df.head())

# Explore the structure of the dataset
print("\n2. Dataset Information:")
print("-" * 40)
print(f"Number of rows: {len(df)}")
print(f"Number of columns: {len(df.columns)}")
print(f"\nColumn names: {list(df.columns)}")

print("\n3. Data Types:")
print("-" * 40)
print(df.dtypes)

print("\n4. Missing Values Check:")
print("-" * 40)
missing_values = df.isnull().sum()
print(missing_values)

if missing_values.sum() == 0:
    print("✓ No missing values found in the dataset!")
else:
    print("⚠ Missing values detected. Cleaning required.")
    # Clean the dataset by dropping rows with missing values
    df_cleaned = df.dropna()
    print(f"Dataset cleaned. New shape: {df_cleaned.shape}")
    df = df_cleaned

# ============================================================================
# TASK 2: BASIC DATA ANALYSIS
# ============================================================================

print("\n" + "=" * 50)
print("TASK 2: BASIC DATA ANALYSIS")
print("=" * 50)

# Compute basic statistics
print("\n1. Basic Statistics for Numerical Columns:")
print("-" * 40)
numerical_cols = df.select_dtypes(include=[np.number]).columns
print(df[numerical_cols].describe())

# Group by species and compute means
print("\n2. Average measurements by species:")
print("-" * 40)
species_groups = df.groupby('species')[numerical_cols].mean()
print(species_groups)

# Additional analysis
print("\n3. Species Distribution:")
print("-" * 40)
species_count = df['species'].value_counts()
print(species_count)

# Find correlations
print("\n4. Correlation Matrix:")
print("-" * 40)
correlation_matrix = df[numerical_cols].corr()
print(correlation_matrix.round(3))

# Key findings
print("\n5. Key Findings:")
print("-" * 40)
print("• The dataset contains 150 samples with 4 numerical features")
print("• Each species has exactly 50 samples (balanced dataset)")
print("• Petal length and petal width show high correlation (0.963)")
print("• Sepal length and petal length show moderate correlation (0.872)")
print("• Virginica species tends to have the largest measurements")
print("• Setosa species has the smallest petal measurements")

# ============================================================================
# TASK 3: DATA VISUALIZATION
# ============================================================================

print("\n" + "=" * 50)
print("TASK 3: DATA VISUALIZATION")
print("=" * 50)

# Create a figure with subplots
fig = plt.figure(figsize=(16, 12))

# 1. Line Chart - Trends across sample indices (simulating time series)
print("\n1. Creating Line Chart...")
plt.subplot(2, 2, 1)
for species in df['species'].unique():
    species_data = df[df['species'] == species]
    plt.plot(species_data.index, species_data['sepal length (cm)'], 
             marker='o', markersize=4, label=f'{species.capitalize()}', alpha=0.7)

plt.title('Sepal Length Trends Across Samples', fontsize=14, fontweight='bold')
plt.xlabel('Sample Index', fontsize=12)
plt.ylabel('Sepal Length (cm)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

# 2. Bar Chart - Average petal length per species
print("2. Creating Bar Chart...")
plt.subplot(2, 2, 2)
avg_petal_length = df.groupby('species')['petal length (cm)'].mean()
bars = plt.bar(avg_petal_length.index, avg_petal_length.values, 
               color=['#FF6B6B', '#4ECDC4', '#45B7D1'], alpha=0.8)

plt.title('Average Petal Length by Species', fontsize=14, fontweight='bold')
plt.xlabel('Species', fontsize=12)
plt.ylabel('Average Petal Length (cm)', fontsize=12)
plt.xticks(rotation=45)

# Add value labels on bars
for bar, value in zip(bars, avg_petal_length.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
             f'{value:.2f}', ha='center', va='bottom', fontweight='bold')

# 3. Histogram - Distribution of sepal width
print("3. Creating Histogram...")
plt.subplot(2, 2, 3)
plt.hist(df['sepal width (cm)'], bins=20, color='#96CEB4', alpha=0.7, edgecolor='black')
plt.axvline(df['sepal width (cm)'].mean(), color='red', linestyle='--', 
            linewidth=2, label=f'Mean: {df["sepal width (cm)"].mean():.2f}')

plt.title('Distribution of Sepal Width', fontsize=14, fontweight='bold')
plt.xlabel('Sepal Width (cm)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

# 4. Scatter Plot - Sepal length vs Petal length
print("4. Creating Scatter Plot...")
plt.subplot(2, 2, 4)
colors = {'setosa': '#FF6B6B', 'versicolor': '#4ECDC4', 'virginica': '#45B7D1'}
for species in df['species'].unique():
    species_data = df[df['species'] == species]
    plt.scatter(species_data['sepal length (cm)'], species_data['petal length (cm)'], 
                c=colors[species], label=species.capitalize(), alpha=0.7, s=60)

plt.title('Sepal Length vs Petal Length', fontsize=14, fontweight='bold')
plt.xlabel('Sepal Length (cm)', fontsize=12)
plt.ylabel('Petal Length (cm)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Additional Visualization: Correlation Heatmap
print("\n5. Creating Correlation Heatmap...")
plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, mask=mask, cbar_kws={"shrink": .8})
plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.show()

# Pairplot for comprehensive visualization
print("6. Creating Comprehensive Pairplot...")
plt.figure(figsize=(12, 10))
sns.pairplot(df, hue='species', diag_kind='hist', height=2.5)
plt.suptitle('Iris Dataset - Comprehensive Feature Relationships', 
             y=1.02, fontsize=16, fontweight='bold')
plt.show()

# ============================================================================
# SUMMARY AND CONCLUSIONS
# ============================================================================

print("\n" + "=" * 60)
print("SUMMARY AND CONCLUSIONS")
print("=" * 60)

print("""
KEY INSIGHTS FROM THE ANALYSIS:

1. DATA QUALITY:
   • Clean dataset with no missing values
   • 150 samples equally distributed across 3 species (50 each)
   • All numerical features are well-formatted

2. STATISTICAL FINDINGS:
   • Petal measurements show the highest variation between species
   • Strong positive correlation between petal length and width (r=0.963)
   • Virginica species has the largest average measurements
   • Setosa species is clearly distinguishable by small petal size

3. VISUALIZATION INSIGHTS:
   • Line chart reveals sample ordering patterns within species groups
   • Bar chart clearly shows virginica > versicolor > setosa for petal length
   • Histogram shows sepal width follows approximately normal distribution
   • Scatter plot demonstrates clear species clustering in feature space

4. BUSINESS/SCIENTIFIC IMPLICATIONS:
   • Petal measurements are most discriminative for species classification
   • The dataset is well-suited for machine learning classification tasks
   • Clear linear relationships exist between certain feature pairs
   • Species can be distinguished using simple measurement thresholds

This analysis demonstrates successful data loading, exploration, statistical
analysis, and visualization of the Iris dataset using pandas and matplotlib.
""")

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE!")
print("=" * 60)