import pandas as pd
import shap
import matplotlib.pyplot as plt
import joblib
import os

os.makedirs('../plots', exist_ok=True)
os.makedirs('../models', exist_ok=True)

X_train = pd.read_csv('../data/X_train.csv')
X_test = pd.read_csv('../data/X_test.csv')

model = joblib.load('../models/xgb_model.pkl')

# shap explainer
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# 1. summary plot (глобальная важность)
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.savefig('../plots/shap_summary.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. bar plot (средняя важность)
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig('../plots/shap_bar.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. waterfall для одного клиента (локальная интерпретация)
sample_idx = 0
shap.waterfall_plot(
    shap.Explanation(
        values=shap_values[sample_idx],
        base_values=explainer.expected_value,
        data=X_test.iloc[sample_idx].values,
        feature_names=X_test.columns.tolist()
    ),
    show=False
)
plt.tight_layout()
plt.savefig('../plots/shap_waterfall.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. force plot для одного клиента
force_plot = shap.force_plot(
    explainer.expected_value,
    shap_values[sample_idx],
    X_test.iloc[sample_idx],
    matplotlib=True,
    show=False
)
plt.tight_layout()
plt.savefig('../plots/shap_force.png', dpi=300, bbox_inches='tight')
plt.close()

# 5. сохраняем shap значения
joblib.dump(shap_values, '../models/shap_values.pkl')
joblib.dump(explainer, '../models/shap_explainer.pkl')

print(f'expected value: {explainer.expected_value:.4f}')
print(f'prediction for sample {sample_idx}: {model.predict_proba(X_test.iloc[[sample_idx]])[0][1]:.4f}')