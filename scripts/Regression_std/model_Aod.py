import numpy as np
import pandas as pd
import tensorflow as tf
import netCDF4 as nc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt


file_path = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/merged_reg_norm_inter.nc'  
ds = nc.Dataset(file_path, 'r')
data = ds.variables['data'][:]

radiance = data[:, 5:136]  
airmass = data[:, 4:5]     
y = data[:, 0]             


radiance = radiance[..., np.newaxis] 


X_train_r, X_test_r, X_train_a, X_test_a, y_train, y_test = train_test_split(
    radiance, airmass, y, test_size=0.2, random_state=42)

y_scaler = StandardScaler()
y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
y_test_scaled = y_scaler.transform(y_test.reshape(-1, 1)).ravel()


input_radiance = tf.keras.Input(shape=(131, 1), name='radiance_input')
x = tf.keras.layers.Conv1D(64, kernel_size=5, activation='relu')(input_radiance)
x = tf.keras.layers.Conv1D(64, kernel_size=5, activation='relu')(x)
x = tf.keras.layers.GlobalMaxPooling1D()(x)

input_airmass = tf.keras.Input(shape=(1,), name='airmass_input')
x = tf.keras.layers.concatenate([x, input_airmass])
x = tf.keras.layers.Dense(64, activation='relu')(x)
x = tf.keras.layers.Dropout(0.3)(x)
x = tf.keras.layers.Dense(32, activation='relu')(x)
output = tf.keras.layers.Dense(1, name='aod_output')(x)

model = tf.keras.Model(inputs=[input_radiance, input_airmass], outputs=output)


optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])


callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=50, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(patience=15, factor=0.5, verbose=1)]

history = model.fit(
    {'radiance_input': X_train_r, 'airmass_input': X_train_a},
    y_train_scaled,
    validation_split=0.2,
    epochs=250,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)


y_pred_scaled = model.predict({'radiance_input': X_test_r, 'airmass_input': X_test_a}).ravel()
y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

pred_df = pd.DataFrame({'Actual_AOD': y_test, 'Predicted_AOD': y_pred})
pred_df.to_csv('aod_prediction_cnn.csv', index=False)


history_df = pd.DataFrame(history.history)
history_df.to_csv('aod_training_history_cnn.csv', index=False)


mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- AOD CNN Prediction Metrics ---")
print(f"MSE = {mse:.4f}")
print(f"MAE = {mae:.4f}")
print(f"R²  = {r2:.4f}")

# Plot
plt.figure(figsize=(5, 5))
plt.scatter(y_test, y_pred, alpha=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.title(f"AOD CNN Prediction (R² = {r2:.3f})")
plt.xlabel('Actual AOD')
plt.ylabel('Predicted AOD')
plt.grid(True)
plt.tight_layout()
plt.show()
