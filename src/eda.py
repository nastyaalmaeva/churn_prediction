import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('../plots', exist_ok=True)

df = pd.read_csv('../data/churn_data.csv')

print('dataset shape:', df.shape)
print('\ncolumns:', df.columns.tolist())
print('\nmissing values:')
print(df.isnull().sum())
print('\ndtypes:')
print(df.dtypes)
print('\nchurn distribution:')
print(df['churn'].value_counts())
print(f'churn rate: {df["churn"].mean():.2%}')

# 1. числовые признаки по классам
num_cols = ['age', 'tenure', 'balance', 'num_products', 'monthly_usage',
            'complaints', 'call_duration', 'satisfaction']

fig, axes = plt.subplots(4, 2, figsize=(14, 16))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    ax = axes[i]
    for churn_val in [0, 1]:
        subset = df[df['churn'] == churn_val][col]
        ax.hist(subset, bins=30, alpha=0.5, label=f'churn={churn_val}')
    ax.set_title(col)
    ax.legend()

axes[-1].axis('off')
plt.tight_layout()
plt.savefig('../plots/numeric_distribution.png', dpi=300)
plt.close()

# 2. boxplot по классам
fig, axes = plt.subplots(4, 2, figsize=(14, 16))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    ax = axes[i]
    sns.boxplot(data=df, x='churn', y=col, ax=ax)
    ax.set_title(col)

axes[-1].axis('off')
plt.tight_layout()
plt.savefig('../plots/boxplots.png', dpi=300)
plt.close()

# 3. категориальные признаки
cat_cols = ['gender', 'contract_type', 'payment_method']

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, col in enumerate(cat_cols):
    pd.crosstab(df[col], df['churn']).plot(kind='bar', ax=axes[i])
    axes[i].set_title(col)
    axes[i].legend(['no churn', 'churn'])

plt.tight_layout()
plt.savefig('../plots/categorical_distribution.png', dpi=300)
plt.close()

# 4. корреляционная матрица
plt.figure(figsize=(12, 10))
corr = df[num_cols + ['churn']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', center=0)
plt.title('correlation matrix')
plt.tight_layout()
plt.savefig('../plots/correlation_matrix.png', dpi=300)
plt.close()

# 5. средние значения по классам
print('\nmean values by churn:')
print(df.groupby('churn')[num_cols].mean().round(2))

# 6. корреляции с churn
print('\ncorrelation with churn:')
print(df[num_cols + ['churn']].corr()['churn'].sort_values(ascending=False))