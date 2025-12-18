import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

import os;
os.listdir('/kaggle/input/')

df = pd.read_csv('/kaggle/input/house-prices-2023-dataset/Cleaned_data_for_model.csv')

df['purpose'] = (df['purpose']=='For Sale').astype(int)

df.head()

print(df.columns)

# Drop the columns we don't want in features
X = df.drop(['Unnamed: 0', 'property_type', 'location', 'city', 'price'], axis=1)

# Target variable
y = df['price']

print(X.head())
print(y.head())


df['purpose'] = (df['purpose']=='For Sale').astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import classification_report
from sklearn.metrics import mean_squared_error, r2_score

model_lg = LinearRegression()
model_lg.fit(X_train, y_train)

# Evaluate
y_pred = model_lg.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print(f"MSE: {mse},\nRSME: {rmse},\nR2: {r2}\n")

# Check few predictions
comparison = pd.DataFrame({"Actual": y_test.values[:10], "Predicted": y_pred[:10]})
print(comparison)

from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.linear_model import Lasso, Ridge, ElasticNet

model_rd = Ridge(alpha=1.0)
model_rd.fit(X_train, y_train)
rd_pred = model_rd.predict(X_test)

model_ls = Lasso(alpha=0.1)
model_ls.fit(X_train, y_train)
ls_pred = model_ls.predict(X_test)

model_en = ElasticNet(alpha=0.1, l1_ratio=0.5)
model_en.fit(X_train, y_train)
en_pred = model_en.predict(X_test)

print("Ridge MSE:", mean_squared_error(y_test, rd_pred))
print("Lasso MSE", mean_squared_error(y_test, ls_pred))
print("Elastic Net:", mean_squared_error(y_test, en_pred))

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

model_dt = DecisionTreeClassifier(max_depth=5, random_state=42)
model_dt.fit(X_train, y_train)
dt_pred = model_dt.predict(X_test)

model_rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model_rf.fit(X_train, y_train)
rf_pred = model_rf.predict(X_test)

print(f"DT MSE:{mean_squared_error(y_test, dt_pred)}")
print(f"DT RMSE:{np.sqrt(mean_squared_error(y_test, dt_pred))}")
print(f"DT R2:{r2_score(y_test, dt_pred)}")
print(f"Random Forest MSE:{mean_squared_error(y_test, rf_pred)}")
print(f"RF RMSE:{np.sqrt(mean_squared_error(y_test, rf_pred))}")
print(f"RF R2:{r2_score(y_test, rf_pred)}")

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

xgb = XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05)
xgb.fit(X_train_scaled, y_train)
y_pred_xgb = xgb.predict(X_test_scaled)

X_train = X_train.rename(columns=lambda x: x.replace(" ", "_").replace(":", "_"))
X_test = X_test.rename(columns=lambda x: x.replace(" ", "_").replace(":", "_"))

lgb = LGBMRegressor(n_estimators=500, learning_rate=0.05, max_depth=-1)
lgb.fit(X_train_scaled, y_train)
y_pred_lgb = lgb.predict(X_test_scaled)

print("XGBoost RSME:", r2_score(y_test, y_pred_xgb))
print("LGBoost RSME:", r2_score(y_test, y_pred_lgb))

print(y_train.min(), y_train.max(), y_train.mean())


from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators':[50, 100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5]
}

from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(n_splits=3)  # use fewer folds


print(y.value_counts())

from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
random_search = RandomizedSearchCV(
    estimator=RandomForestRegressor(),
    param_distributions=param_grid,
    n_iter=10,   # try only 10 random combos
    cv=3,        # fewer folds → faster
    n_jobs=-1,
    scoring='neg_mean_squared_error'
)

random_search.fit(X_train, y_train)


X_small = X_train.sample(5000, random_state=42)  # just 5k rows
y_small = y_train.loc[X_small.index]
random_search.fit(X_small, y_small)


print("Best Parameters:", random_search.best_params_)


print("Best Score (neg MSE):", random_search.best_score_)


best_params = random_search.best_params_

final_model = RandomForestRegressor(**best_params, n_jobs=-1)
final_model.fit(X_train, y_train)


from sklearn.metrics import mean_squared_error, r2_score

y_pred = final_model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("MSE:", mse)
print("RMSE:", rmse)
print("R²:", r2)


import matplotlib.pyplot as plt
import pandas as pd

# Get feature importances
importances = final_model.feature_importances_
features = X_train.columns

# Put into DataFrame for easy sorting
fi_df = pd.DataFrame({"Feature": features, "Importance": importances})
fi_df = fi_df.sort_values("Importance", ascending=False)

# Plot
plt.figure(figsize=(8,5))
plt.barh(fi_df["Feature"], fi_df["Importance"])
plt.gca().invert_yaxis()  # Most important on top
plt.xlabel("Feature Importance")
plt.title("Feature Importance in RandomForest")
plt.show()


import shap

# Explain model predictions using SHAP
explainer = shap.TreeExplainer(xgb)  # works with RandomForest/XGB/LGBM
shap_values = explainer.shap_values(X_test)

# Summary plot (overall importance + direction of impact)
shap.summary_plot(shap_values, X_test)

# Force plot (explain one specific prediction)
shap.force_plot(explainer.expected_value, shap_values[0,:], X_test.iloc[0,:])


