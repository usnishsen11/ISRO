# -*- coding: utf-8 -*-
"""
Created on Mon Aug  4 09:16:46 2025

@author: Uddhav Sen
"""

import pandas as pd
import numpy as np
import smogn
import matplotlib.pyplot as plt
import netCDF4 as nc

file_path = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/merged_reg_norm_inter.nc'  
ds = nc.Dataset(file_path, 'r')
data = ds.variables['data'][:]

# Combine into a DataFrame for SMOGN
#columns = [f'radiance_{i}' for i in range(1016)] + ['airmass']
#df = pd.DataFrame(X, columns=columns)
#df['AOD'] = y  # target

X= data[:, 4:]  
    
y = data[:, 0]             

columns = [f'feat_{i}' for i in range(X.shape[1])]
df = pd.DataFrame(X, columns=columns)
df['AOD'] = y


plt.hist(y, bins=100, color='skyblue', edgecolor='k')
plt.title("Original AOD Distribution")
plt.xlabel("AOD")
plt.ylabel("Frequency")
plt.grid(True)
plt.show()

# === Apply SMOGN ===
df_bal = smogn.smoter(
    data=df,
    y='AOD',
    k=5,
    samp_method='extreme',  
    rel_thres=0.8,          
    rel_method='auto',     
    under_samp=True         
)

# Visualize balanced AOD distribution
plt.hist(df_bal['AOD'], bins=100, color='orange', edgecolor='k')
plt.title("Balanced AOD Distribution (SMOGN)")
plt.xlabel("AOD")
plt.ylabel("Frequency")
plt.grid(True)
plt.show()


X_bal = df_bal.drop('AOD', axis=1).values
y_bal = df_bal['AOD'].values

# Save balanced dataset if needed
np.savez('aod_smogn_balanced.npz', X=X_bal, y=y_bal)
