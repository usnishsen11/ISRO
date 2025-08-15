#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 30 18:00:15 2025

@author: Imran_p1
"""
import os
from tqdm import tqdm
from sklearn.feature_selection import mutual_info_classif
import numpy as np
import netCDF4 as nc
from netCDF4 import Dataset
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score
from tensorflow.keras.layers import LayerNormalization, MultiHeadAttention, Dense, Input, GlobalAveragePooling1D
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

infile = r'D:\Orbiting Carbon Observatory-2(SAC)\feature importance\averaged_m5.nc'
ds = nc.Dataset(infile, 'r')
data = ds.variables['data'][:]  


m = data[:, 0].reshape(-1, 1)  
#cos_sza=data[:, 0].reshape(-1,1)
#cos_sounding=data[:, 1].reshape(-1,1)
radiance = data[:, 2:]       
X = np.hstack((m,radiance))
#m = m.reshape(-1, 1) 
#scaler = MinMaxScaler(feature_range=(0, 1))
#m_scaled = scaler.fit_transform(m) 
#X = np.hstack((m_scaled, radiance))


#y = data[:, 1].astype(int)
y = data[:, 1].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)






  

#Model_1
'''
model_1 = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1],)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')                      # 3-class output
])

model_1.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])


history = model_1.fit(X_train, y_train, epochs=200, batch_size=64, validation_split=0.1, verbose=1)


y_pred = model_1.predict(X_test)
y_pred_labels = np.argmax(y_pred, axis=1)

#Model_2
model_2 = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1],)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(64    , activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')
])

model_2.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)

history = model_2.fit(X_train, y_train,epochs=200,batch_size=64,validation_split=0.2,verbose=1,callbacks=[callback])

y_pred = model_2.predict(X_test)
y_pred_labels = np.argmax(y_pred, axis=1)
'''
#Model-3
X_cnn = X_train[..., np.newaxis]  
X_cnn_1=X_test[..., np.newaxis]
model_3 = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1], 1)),
    tf.keras.layers.Conv1D(64, kernel_size=5, activation='relu'),
    tf.keras.layers.Conv1D(64, kernel_size=5, activation='relu'),
    tf.keras.layers.GlobalMaxPooling1D(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')
])

model_3.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=150, restore_best_weights=True)
history=model_3.fit(X_cnn, y_train, epochs=50, batch_size=64, validation_split=0.1, callbacks=[callback])

y_pred = model_3.predict(X_cnn_1)
y_pred_labels = np.argmax(y_pred, axis=1)
'''
#Model-4

X_lstm = X_train[..., np.newaxis]  
X_lstm_1 =X_test[..., np.newaxis]
model_4 = tf.keras.Sequential([
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64, return_sequences=True), input_shape=(X.shape[1], 1)),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')
])

model_4.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)
history=model_4.fit(X_lstm, y_train, epochs=100, batch_size=64, validation_split=0.1, callbacks=[callback])

y_pred = model_4.predict(X_lstm_1)
y_pred_labels = np.argmax(y_pred, axis=1)

#overall_accuracy = accuracy_score(y_test, y_pred)
#print(f"\nOverall Accuracy on Test Set: {overall_accuracy:.4f}")

#Model-5

def trans_enco(inputs, num_heads, dff):
    attn_output = MultiHeadAttention(num_heads=num_heads, key_dim=64)(inputs, inputs)
    attn_output = LayerNormalization()(inputs + attn_output)
   
    ffn = Dense(dff, activation='relu')(attn_output)
    ffn = Dense(inputs.shape[-1])(ffn)
    return LayerNormalization()(attn_output + ffn)

inputs = Input(shape=(X.shape[1], 1))
x = trans_enco(inputs, num_heads=4, dff=128)
x = GlobalAveragePooling1D()(x)
x = Dense(64, activation='relu')(x)
outputs = Dense(3, activation='softmax')(x)

model_5 = tf.keras.Model(inputs, outputs)
model_5.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)
history=model_5.fit(X_train[..., np.newaxis], y_train, epochs=100, batch_size=64, validation_split=0.1, callbacks=[callback])

y_pred = model_5.predict(X_test[..., np.newaxis])
y_pred_labels = np.argmax(y_pred, axis=1)


#Model-6=0.86
input_layer = tf.keras.Input(shape=(X.shape[1],))
encoded = tf.keras.layers.Dense(128, activation='relu')(input_layer)
encoded = tf.keras.layers.Dense(64, activation='relu')(encoded)
decoded = tf.keras.layers.Dense(32, activation='relu')(encoded)
decoded = tf.keras.layers.Dense(X.shape[1], activation='linear')(decoded)
classifier_output = tf.keras.layers.Dense(3, activation='softmax')(encoded)

model_6 = tf.keras.Model(inputs=input_layer, outputs=classifier_output)
model_6.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)
history=model_6.fit(X_train, y_train, epochs=100, batch_size=64, validation_split=0.1, callbacks=[callback])

y_pred = model_6.predict(X_test)
y_pred_labels = np.argmax(y_pred, axis=1)
'''
history_df = pd.DataFrame(history.history)
history_csv_path = 'model3_training_history.csv'
history_df.to_csv(history_csv_path, index=False)

print(f"Training history saved to: {history_csv_path}")

cm = confusion_matrix(y_test, y_pred_labels)
cr = classification_report(y_test, y_pred_labels)

cm_percent = (cm / cm.sum())*100
annot_labels = np.array([["{:.2f}%".format(val) for val in row] for row in cm_percent])

# Plot heatmap
plt.figure(figsize=(6, 5),dpi=300)
sns.heatmap(cm_percent, annot=annot_labels, fmt='', cmap='Blues',
            xticklabels=['Clear', 'Cloudy', 'Undetermined'], yticklabels=['Clear', 'Cloudy', 'Undetermined'])


#plt.figure(figsize=(6, 5))
#sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Clear', 'Cloudy', 'Undetermined'], yticklabels=['Clear', 'Cloudy', 'Undetermined'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.tight_layout()
#plt.savefig(r'/home/Imran_p1/work/usnish/images/cm_cnn_SMOTE_averaged_50k.png',dpi=300)
plt.show()
print("Classification Report:")
print(cr)
'''
plt.figure(figsize=(12, 5),dpi=300)

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training vs Validation Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss - Sparse Categorical Crossentropy')
plt.title('Training vs Validation Loss')
plt.legend()

plt.tight_layout()
plt.savefig(r'/home/Imran_p1/work/usnish/images/training_vs_testing_curve_averaged_50k.png',dpi=300)
plt.show()

'''
plt.figure(figsize=(10, 5), dpi=300)


fig, ax1 = plt.subplots(figsize=(10, 5), dpi=300)

color = 'tab:red'
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss (Sparse Categorical Crossentropy)', color=color)
ax1.plot(history.history['loss'], label='Train Loss', color='red', linestyle='-')
ax1.plot(history.history['val_loss'], label='Val Loss', color='red', linestyle='--')
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx()
color = 'tab:blue'
ax2.set_ylabel('Accuracy', color=color)
ax2.plot(history.history['accuracy'], label='Train Accuracy', color='blue', linestyle='-')
ax2.plot(history.history['val_accuracy'], label='Val Accuracy', color='blue', linestyle='--')
ax2.tick_params(axis='y', labelcolor=color)


lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')


plt.title('Training vs Validation Loss and Accuracy')
fig.tight_layout()
#plt.savefig(r'/home/Imran_p1/work/usnish/images/training_loss_accuracy_dualaxis.png', dpi=300)
plt.show()


out_dir = r'/home/Imran_p1/work/usnish/images/'
os.makedirs(out_dir, exist_ok=True)


print("Computing Feature Ablation")
original_acc = model_3.evaluate(X_cnn_1, y_test, verbose=0)[1]
ablation_scores = []
for i in tqdm(range(103)):
    X_ablated = X_cnn_1.copy()
    X_ablated[:, i, 0] = 0
    acc = model_3.evaluate(X_ablated, y_test, verbose=0)[1]
    ablation_scores.append(original_acc - acc)


print("Computing Permutation Importance...")
perm_scores = []
for i in tqdm(range(103)):
    X_perm = X_cnn_1.copy()
    np.random.shuffle(X_perm[:, i, 0])
    acc = model_3.evaluate(X_perm, y_test, verbose=0)[1]
    perm_scores.append(original_acc - acc)



print("Computing Mutual Information...")
X_train_flat = X_cnn.reshape((X_cnn.shape[0], X_cnn.shape[1]))
mi_scores = mutual_info_classif(X_train_flat, y_train, discrete_features=False, random_state=42)


print("Computing Gini Importance...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_flat, y_train)
gini_scores = rf_model.feature_importances_





label_csv_path = r'D:\Orbiting Carbon Observatory-2(SAC)\feature importance\averaged_wavelengths.csv'
labels = pd.read_csv(label_csv_path, header=None).squeeze().astype(float).round(2).astype(str).tolist()
labels = ['air mass'] + labels  

indices = np.arange(len(labels))
bar_width = 0.4


fig, ax = plt.subplots(figsize=(12, 25), dpi=300)


ax.barh(indices - bar_width/2, mi_scores, height=bar_width, label='Mutual Information', color='skyblue')
ax.barh(indices + bar_width/2, perm_scores, height=bar_width, label='Permutation Importance', color='orange')
ax.barh(indices + bar_width, gini_scores, height=bar_width, label='Gini Importance', color='seagreen')

ytick_locs = np.arange(0, len(labels), 4)
ytick_labels = [labels[i] if i != 0 else 'air mass' for i in ytick_locs]

ax.set_yticks(ytick_locs)
ax.set_yticklabels(ytick_labels, fontsize=10)
ax.invert_yaxis() 

ax.set_xlabel("Importance Score", fontsize=12)
ax.set_title("Feature Importance Comparison (MI vs PI)", fontsize=14)
ax.legend(fontsize=10)
ax.grid(axis='x', linestyle='--', alpha=0.6)

plt.tight_layout()
#plt.savefig(os.path.join(out_dir, "feature_importance_comparison_horizontal.png"), dpi=300)
plt.show()



