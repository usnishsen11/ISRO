# -*- coding: utf-8 -*-
"""
Created on Sat Aug  2 17:06:48 2025

@author: Uddhav Sen
"""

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


y = data[:, 1:3]   
X = data[:, 4:]    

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
    tf.keras.layers.Dense(2) 
])

def root_mean_squared_error(y_true, y_pred):
    return tf.sqrt(tf.reduce_mean(tf.square(y_pred - y_true), axis=-1))

optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
model.compile(optimizer=optimizer, loss='mse', metrics=['mae',root_mean_squared_error])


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
y_pred = y_scaler.inverse_transform(y_pred_scaled)


history_df = pd.DataFrame(history.history)
history_csv_path = 'regression_training_history.csv'
history_df.to_csv(history_csv_path, index=False)

label_names = [ 'O2_REFLECTANCE', 'surface_press']
pred_df = pd.DataFrame(np.hstack((y_test, y_pred)),
                       columns=[f'Actual_{name}' for name in label_names] +
                               [f'Predicted_{name}' for name in label_names])

pred_csv_path = 'regression_preds.csv'
pred_df.to_csv(pred_csv_path, index=False)


mse = mean_squared_error(y_test, y_pred, multioutput='raw_values')
mae = mean_absolute_error(y_test, y_pred, multioutput='raw_values')
r2 = r2_score(y_test, y_pred, multioutput='raw_values')

label_names = ['AOD_total_column', 'BRDF_O2_reflectance',
               'surface_pressure_fph', 'surface_pressure_uncert_fph']

print("\n--- Evaluation Metrics ---")
for i, name in enumerate(label_names):
    print(f"{name}:")
    print(f"   MSE = {mse[i]:.4f}")
    print(f"   MAE = {mae[i]:.4f}")
    print(f"   R²  = {r2[i]:.4f}")


for i in range(4):
    plt.figure(figsize=(5, 5))
    plt.scatter(y_test[:, i], y_pred[:, i], alpha=0.3)
    plt.plot([y_test[:, i].min(), y_test[:, i].max()],
             [y_test[:, i].min(), y_test[:, i].max()], 'r--')
    plt.title(f"{label_names[i]} (R² = {r2[i]:.3f})")
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.grid(True)
    plt.tight_layout()
    plt.show()
