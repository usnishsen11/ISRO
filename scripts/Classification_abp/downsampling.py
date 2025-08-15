#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 23 16:08:36 2025

@author: Imran_p1
"""
'''
import numpy as np
from netCDF4 import Dataset

# Path to your original NetCDF file
filename = r'/home/Imran_p1/work/usnish/Final-nc/Final-nc/merged-normalized_cleaned.nc'
# Open in read mode to compute means only
with Dataset(filename, 'r') as nc:
    var_name = [v for v in nc.variables if nc.variables[v].ndim >= 2][0]
    data = nc.variables[var_name][:]
    selected_columns = data[:, 2:3]
    #row_means = np.mean(selected_columns, axis=1)
    values=np.concatenate(selected_columns)

    print(values)
'''



import numpy as np
from netCDF4 import Dataset
import netCDF4 as nc
from sklearn.utils import resample
#filename = r'/home/Imran_p1/work/usnish/Full-Data/merged_normalised.nc'
filename = r'/home/Imran_p1/work/usnish/Jan/merge_without_Jul.nc'
ds=nc.Dataset(filename)

data=ds.variables['data'][:]
#labels = data[:, 1]
labels  = data[:, 2]
unique, counts = np.unique(labels, return_counts=True)

for u, c in zip(unique, counts):
    print(f"Class {int(u)}: {c} values\n")

class_0 = data[labels == 0]
class_1 = data[labels == 1]
class_2 = data[labels == 2] 

class_0_down = resample(class_0, replace=False, n_samples=200000, random_state=42)
class_1_down = resample(class_1, replace=False, n_samples=200000, random_state=42)
#class_0_down = resample(class_0, replace=False, n_samples=10000, random_state=42)
#class_1_down = resample(class_1, replace=False, n_samples=10000, random_state=42)



balanced_data = np.vstack([class_0_down, class_1_down, class_2])
np.random.seed(42)
np.random.shuffle(balanced_data)


unique_1, counts_1 = np.unique(balanced_data[:, 2], return_counts=True)
for u, c in zip(unique_1, counts_1):
    print(f"Class {int(u)}: {c} values")



output_path = r'/home/Imran_p1/work/usnish/Jan/merged_without_Jul_bal_200k.nc'
nc_out = Dataset(output_path, "w", format="NETCDF4")

num_samples = balanced_data.shape[0]
num_features = balanced_data.shape[1]

nc_out.createDimension("samples", num_samples)
nc_out.createDimension("features", num_features)

data_var = nc_out.createVariable("data", np.float32, ("samples", "features"))

data_var[:, :] = balanced_data

nc_out.close()

print(f"\n NetCDF file saved as: {output_path}")



















        
        
