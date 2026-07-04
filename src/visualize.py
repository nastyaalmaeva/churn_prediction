import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, roc_auc_score, roc_curve
import joblib
import os

os.makedirs('../plots', exist_ok=True)

X_test = pd.read_csv('../data/X_test.csv')
y_test = pd.read_csv('../data/y_test.csv').values.ravel()

models = {
    'XGBoost': joblib.load('../models/xgb_model.pkl'),
    'LightGBM': joblib.load('../models/lgb_model.pkl'),
    'CatBoost': joblib.load('../models/catboost_model.pkl')
}

# 1. матрицы ошибок
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for idx, (name, model) in enumerate(models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx])
    axes[idx].set_title(name)
    axes[idx].set_xlabel('predicted')
    axes[idx].set_ylabel('true')

plt.tight_layout()
plt.savefig('../plots/confusion_matrices.png', dpi=300)
plt.close()

# 2. roc кривые
plt.figure(figsize=(10, 8))

for name, model in models.items():
    y_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.plot(fpr, tpr, label=f'{name} (auc = {auc:.4f})')

plt.plot([0, 1], [0, 1], 'k--', label='random')
plt.xlabel('false positive rate')
plt.ylabel('true positive rate')
plt.title('roc curves')
plt.legend()
plt.tight_layout()
plt.savefig('../plots/roc_curves.png', dpi=300)
plt.close()

# 3. сравнение метрик
metrics = []
for name, model in models.items():
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics.append({
        'model': name,
        'accuracy': accuracy_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_proba)
    })

metrics_df = pd.DataFrame(metrics)
print(metrics_df)

# 4. bar chart
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

metrics_df.plot(x='model', y='accuracy', kind='bar', ax=axes[0], legend=False)
axes[0].set_title('accuracy')
axes[0].set_ylim(0, 1)

metrics_df.plot(x='model', y='roc_auc', kind='bar', ax=axes[1], legend=False, color='green')
axes[1].set_title('roc-auc')
axes[1].set_ylim(0, 1)

plt.tight_layout()
plt.savefig('../plots/metrics_comparison.png', dpi=300)
plt.close()
