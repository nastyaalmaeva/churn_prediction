import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

os.makedirs('../models', exist_ok=True)

df = pd.read_csv('../data/churn_data.csv')

# отделяем признаки и целевую
X = df.drop('churn', axis=1)
y = df['churn'].values

# категориальные признаки
cat_cols = ['gender', 'contract_type', 'payment_method']
num_cols = [col for col in X.columns if col not in cat_cols]

# кодирование категорий
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# масштабирование числовых
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# сохраняем
X_train.to_csv('../data/X_train.csv', index=False)
X_test.to_csv('../data/X_test.csv', index=False)
pd.DataFrame({'churn': y_train}).to_csv('../data/y_train.csv', index=False)
pd.DataFrame({'churn': y_test}).to_csv('../data/y_test.csv', index=False)

joblib.dump(scaler, '../models/scaler.pkl')
joblib.dump(label_encoders, '../models/label_encoders.pkl')
joblib.dump(num_cols, '../models/num_cols.pkl')
joblib.dump(cat_cols, '../models/cat_cols.pkl')

print(f'train: {len(X_train)}, test: {len(X_test)}')
print(f'churn in train: {y_train.mean():.2%}')
print(f'churn in test: {y_test.mean():.2%}')