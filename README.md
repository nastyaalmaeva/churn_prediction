# Churn Prediction

Предсказание оттока клиентов с интерпретацией моделей.

## Данные

10 000 клиентов с демографическими и поведенческими признаками. Целевая переменная — отток (churn).

### Признаки

| Признак | Тип | Описание |
|---------|-----|----------|
| age | числовой | возраст клиента |
| tenure | числовой | стаж в месяцах |
| balance | числовой | баланс на счету |
| num_products | числовой | количество продуктов |
| monthly_usage | числовой | ежемесячное использование |
| complaints | числовой | количество жалоб |
| call_duration | числовой | длительность звонков |
| satisfaction | числовой | оценка удовлетворённости |
| gender | категориальный | пол |
| contract_type | категориальный | тип контракта |
| payment_method | категориальный | способ оплаты |

## Методы

Три алгоритма градиентного бустинга:

- XGBoost
- LightGBM
- CatBoost

## Интерпретация

- SHAP — глобальная и локальная интерпретация
- LIME — локальная интерпретация для отдельных предсказаний

## Результаты

| Модель | Accuracy | ROC-AUC |
|--------|----------|---------|
| XGBoost | 0.854 | 0.921 |
| LightGBM | 0.856 | 0.922 |
| CatBoost | 0.854 | 0.920 |

## Запуск

```bash
pip install -r requirements.txt

python src/generate_data.py
python src/eda.py
python src/preprocess.py

python src/train_xgb.py
python src/train_lgb.py
python src/train_catboost.py

python src/interpret_shap.py
python src/interpret_lime.py

python src/visualize.py