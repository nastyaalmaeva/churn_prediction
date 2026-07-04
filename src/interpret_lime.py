import pandas as pd
import lime.lime_tabular
import matplotlib.pyplot as plt
import joblib
import os

os.makedirs('../plots', exist_ok=True)

X_train = pd.read_csv('../data/X_train.csv')
X_test = pd.read_csv('../data/X_test.csv')
model = joblib.load('../models/xgb_model.pkl')

# lime explainer
explainer = lime.lime_tabular.LimeTabularExplainer(
    X_train.values,
    feature_names=X_train.columns.tolist(),
    class_names=['no churn', 'churn'],
    mode='classification'
)

# объяснение для одного клиента
sample_idx = 0
exp = explainer.explain_instance(
    X_test.iloc[sample_idx].values,
    model.predict_proba,
    num_features=10
)

# сохраняем как html
exp.save_to_file('../plots/lime_explanation.html')

# визуализация
fig = exp.as_pyplot_figure()
plt.tight_layout()
plt.savefig('../plots/lime_explanation.png', dpi=300, bbox_inches='tight')
plt.close()
