import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

# ==========================================
# [cite_start]1. Load Data & Initial Inspection [cite: 9]
# ==========================================
# Load the dataset (Make sure titanic.csv is in your folder)
try:
    df = pd.read_csv("titanic.csv")
    print("Data Shape:", df.shape)
    print("\nData Types:\n", df.dtypes)

    # [cite_start]Check for missing values [cite: 10]
    print("\nMissing Values:\n", df.isnull().sum())

    # [cite_start]Summary Statistics [cite: 12]
    print("\nSummary Stats:\n", df.describe(include='all'))

except FileNotFoundError:
    print("Error: 'titanic.csv' not found. Please ensure the dataset is in the directory.")
    # Create dummy data for demonstration if file is missing
    data = {
        'Survived': np.random.choice([0, 1], 891),
        'Pclass': np.random.choice([1, 2, 3], 891),
        'Sex': np.random.choice(['male', 'female'], 891),
        'Age': np.random.normal(30, 15, 891),
        'Fare': np.random.exponential(30, 891),
        'Embarked': np.random.choice(['S', 'C', 'Q'], 891),
        'Parch': np.random.randint(0, 3, 891)
    }
    df = pd.DataFrame(data)
    print("\n(Using dummy data for demonstration purposes)")

# ==========================================
# [cite_start]2. Data Cleaning & Imputation [cite: 13]
# ==========================================
# [cite_start]Fill missing Age with Median [cite: 14]
df['Age'] = df['Age'].fillna(df['Age'].median())

# [cite_start]Fill missing Embarked with Mode [cite: 15]
if df['Embarked'].isnull().sum() > 0:
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

print("\nMissing Values After Imputation:\n", df.isnull().sum())

# ==========================================
# [cite_start]3. Distribution Analysis [cite: 17]
# ==========================================
# [cite_start]Numerical Features (Histograms + Boxplots) [cite: 18]
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# Age Distribution
sns.histplot(df['Age'], bins=30, kde=True, ax=ax[0])
[cite_start]ax[0].set_title('Age Distribution') [cite: 20]

# Fare by Class
sns.boxplot(x='Pclass', y='Fare', data=df, ax=ax[1])
[cite_start]ax[1].set_title('Fare by Class') [cite: 20]

plt.tight_layout()
plt.show()

# [cite_start]Categorical Features (Countplots) [cite: 19]
plt.figure(figsize=(8, 4))
sns.countplot(x='Sex', hue='Survived', data=df)
[cite_start]plt.title('Survival by Gender') [cite: 21]
plt.show()

# ==========================================
# [cite_start]4. Correlation & Relationships [cite: 24]
# ==========================================
# [cite_start]Correlation Matrix (Heatmap) [cite: 25, 28]
plt.figure(figsize=(10, 6))
# numeric_only=True is required for recent pandas versions
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

# [cite_start]Cross-Tabulation (Categorical Relationships) [cite: 29]
# Pclass vs Survived normalized percentages
crosstab_res = pd.crosstab(df['Pclass'], df['Survived'], normalize='index') * 100
[cite_start]print("\nSurvival Percentage by Class:\n", crosstab_res) [cite: 30]

# ==========================================
# [cite_start]5. Outlier Detection [cite: 34]
# ==========================================
# [cite_start]Boxplot for Fare Outliers [cite: 35]
plt.figure(figsize=(8, 4))
sns.boxplot(x=df['Fare'])
[cite_start]plt.title('Fare Outliers') [cite: 37]
plt.show()

# [cite_start]Z-Score Analysis [cite: 38]
[cite_start]z_scores = np.abs(stats.zscore(df['Fare'])) [cite: 40]
[cite_start]outliers = df[z_scores > 3] [cite: 41]
[cite_start]print(f"\nFound {len(outliers)} fare outliers (Z-score > 3)") [cite: 42]

# ==========================================
# [cite_start]6. Advanced Visualizations [cite: 46]
# ==========================================
# [cite_start]Faceted Analysis [cite: 47]
# Analyzing Age distribution split by Survived (col) and Pclass (row)
g = sns.FacetGrid(df, col='Survived', row='Pclass', height=3)
[cite_start]g.map(sns.histplot, 'Age', bins=20) [cite: 48]
plt.show()

# [cite_start]Pairplot for Multivariate Analysis [cite: 49]
# Checking relationships between Age, Fare, Parch, and Survived
[cite_start]sns.pairplot(df[['Age', 'Fare', 'Parch', 'Survived']], hue='Survived') [cite: 50]
plt.show()

print("\nEDA Task Complete. Proceed to report generation.")
