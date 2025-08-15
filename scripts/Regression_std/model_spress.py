import numpy as np
import pandas as pd
import tensorflow as tf
import netCDF4 as nc
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler


file_path = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/merged_reg_norm_inter_avg.nc'
ds = nc.Dataset(file_path, 'r')
data = ds.variables['data'][:]



m = data[:, 4:5]
Y_hpa = data[:, 2:3] / 100.0
y = np.log10(m * (Y_hpa ** 2))


X = data[:, 5:]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


y_scaler = StandardScaler()
y_train_scaled = y_scaler.fit_transform(y_train)
y_test_scaled = y_scaler.transform(y_test)


model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1],)),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1)
])

optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])


callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=50, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(patience=15, factor=0.5, verbose=1)
]


history = model.fit(
    X_train, y_train_scaled,
    validation_split=0.2,
    epochs=250,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)


y_pred_scaled = model.predict(X_test)
y_pred_log = y_scaler.inverse_transform(y_pred_scaled)
y_test_log = y_scaler.inverse_transform(y_test_scaled)


history_df = pd.DataFrame(history.history)
history_df.to_csv('regression_training_history_spress_fph_log.csv', index=False)


pred_df = pd.DataFrame(np.hstack((y_test_log, y_pred_log)),
                       columns=['Actual_log10_mY2', 'Predicted_log10_mY2'])
pred_df.to_csv('regression_preds_spress_fph_log.csv', index=False)


mse = mean_squared_error(y_test_log, y_pred_log)
mae = mean_absolute_error(y_test_log, y_pred_log)
r2 = r2_score(y_test_log, y_pred_log)
rmse = np.sqrt(mse)

print("\nEvaluation Metrics (in log10(m * Y²) space)")
print(f"   MSE  = {mse:.4f}")
print(f"   MAE  = {mae:.4f}")
print(f"   R²   = {r2:.4f}")
print(f"   RMSE = {rmse:.4f}")

import xgboost as xgb
reg = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05)
reg.fit(X_train, y_train.ravel())
y_pred = reg.predict(X_test)
print(r2_score(y_test, y_pred))

plt.figure(figsize=(5, 5))
plt.scatter(y_test_log, y_pred_log, alpha=0.3)
plt.plot([np.min(y_test_log), np.max(y_test_log)],
         [np.min(y_test_log), np.max(y_test_log)], 'r--')
plt.title(f"log10(m * Y²)- Surface Pressure fph (R² = {r2:.3f}, RMSE = {rmse:.4f})")
plt.xlabel('Actual (log10(m * Y²))')
plt.ylabel('Predicted (log10(m * Y²))')
plt.grid(True)
plt.tight_layout()
#plt.savefig(r'surface_presssure_fph.png',dpi=300)
plt.show()
