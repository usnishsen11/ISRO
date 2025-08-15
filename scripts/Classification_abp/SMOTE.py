#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  1 11:39:28 2025

@author: Imran_p1
"""

import numpy as np
import netCDF4 as nc
from imblearn.over_sampling import SMOTE
from collections import Counter


infile = r'/home/Imran_p1/work/usnish/Full-Data/merged_nor_bal_inter_m9_100k.nc'
ds = nc.Dataset(infile, 'r')
data = ds.variables['data'][:]  
ds.close()

'''
m = data[:, 0].reshape(-1, 1)        
labels = data[:, 1].astype(int)           
radiances = data[:, 2:]                     

X = np.hstack((m, radiances))        
y = labels
'''
#cos_sza=data[:, 0].reshape(-1,1)
#cos_sounding=data[:, 1].reshape(-1,1)
m=data[:,0].reshape(-1,1)
labels=data[:, 1].astype(int)
radiances=data[:, 2:]
X=np.hstack((m,radiances))
y=labels
print(f" Before SMOTE: {Counter(y)}")

sm = SMOTE(random_state=42)
X_resampled, y_resampled = sm.fit_resample(X, y)

print(f"After SMOTE: {Counter(y_resampled)}")


#cos_sza_resampled = X_resampled[:, 0].reshape(-1, 1)
#cos_sounding_resampled = X_resampled[:, 1].reshape(-1, 1)
m_resampled=X_resampled[:,0].reshape(-1,1)
radiances_resampled = X_resampled[:, 1:]
labels_resampled = y_resampled.reshape(-1, 1)

final_data = np.hstack((m_resampled, labels_resampled, radiances_resampled))
#final_data = np.hstack((cos_sza_resampled,cos_sounding_resampled, labels_resampled, radiances_resampled))  


outfile = r'/home/Imran_p1/work/usnish/Full-Data/merged_nor_bal_inter_m9_100k_SMOTE.nc'
n_samples, n_features = final_data.shape

with nc.Dataset(outfile, 'w', format='NETCDF4') as out_ds:
    out_ds.createDimension('sample', n_samples)
    out_ds.createDimension('feature', n_features)

    data_var = out_ds.createVariable('data', 'f4', ('sample', 'feature'))
    data_var[:, :] = final_data
print(f"\nSaved balanced NetCDF file: {outfile}")