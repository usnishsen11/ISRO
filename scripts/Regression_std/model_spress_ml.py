import numpy as np
import pandas as pd
import netCDF4 as nc
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
from scipy.stats import randint, uniform


file_path = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/merged_reg_norm_inter_avg.nc'
ds = nc.Dataset(file_path, 'r')
data = ds.variables['data'][:]


Y_pa = data[:, 2:3]
m = data[:, 4:5]
Y_hpa = Y_pa / 100.0
y = np.log10(m * (Y_hpa ** 2)).ravel()


X = data[:, 5:]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


param_dist = {
    'n_estimators': randint(200, 500),
    'max_depth': randint(3, 12),
    'learning_rate': uniform(0.01, 0.2),
    'subsample': uniform(0.5, 0.5),
    'colsample_bytree': uniform(0.5, 0.5),
    'reg_alpha': uniform(0, 0.5),
    'reg_lambda': uniform(0.5, 1.0),
}

xgb_base = XGBRegressor(
    objective='reg:squarederror',
    random_state=42,
    verbosity=0
)


search = RandomizedSearchCV(
    xgb_base,
    param_distributions=param_dist,
    n_iter=50,               
    scoring='r2',
    cv=3,
    verbose=1,
    n_jobs=-1
)

search.fit(X_train, y_train)


best_model = search.best_estimator_

y_pred = best_model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mse)

print("\n Best Hyperparameters:")
print(search.best_params_)

print("\n📊 Evaluation Metrics (XGBoost tuned):")
print(f"   MSE  = {mse:.4f}")
print(f"   MAE  = {mae:.4f}")
print(f"   RMSE = {rmse:.4f}")
print(f"   R²   = {r2:.4f}")


plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.3)
plt.plot([np.min(y_test), np.max(y_test)],
         [np.min(y_test), np.max(y_test)], 'r--')
plt.title(f"XGBoost (Tuned): log10(m * Y²)\nR² = {r2:.3f}")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.grid(True)
plt.tight_layout()
plt.show()
