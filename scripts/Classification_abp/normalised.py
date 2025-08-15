#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 30 12:09:48 2025

@author: Imran_p1
"""

import numpy as np
import netCDF4 as nc
from netCDF4 import Dataset

# Path to original file
#filename =r'/home/Imran_p1/work/usnish/Full-Data/merged.nc'
#filename = r'/home/Imran_p1/work/usnish/Jan/merge_without_Jul.nc'
filename= r'/home/Imran_p1/work/usnish/Jan/merged_without_Jul_bal_200k.nc'

#ds = nc.Dataset(filename, 'r')
#data = ds.variables['data'][:]



with Dataset(filename, 'r') as nc:
    var_name = [v for v in nc.variables if nc.variables[v].ndim == 2][0]
    data = nc.variables[var_name][:]

    labels = data[:, 2]
    sza_deg = data[:, 0]
    cos_sza = np.cos(np.deg2rad(sza_deg))
    sounding_za_deg=data[:, 1]
    cos_sounding=np.cos(np.deg2rad(sounding_za_deg))
    m=(1/cos_sza) +(1/cos_sounding)

    
    row_means = np.mean(data[:, 868+1016:900+1016], axis=1)

    print("Computed cos(SZA) and Ic row means.")

import shutil

normalized_file = r'/home/Imran_p1/work/usnish/Jan/merged_without_Jul_bal_norm_200k.nc'

#np.any(np.isnan(data[:,1018:2034]))

shutil.copyfile(filename, normalized_file)


#rad[:]=data[:, 1019:2035]/(row_means[:, None])
with Dataset(normalized_file, 'r+') as nc:
    #var_name = [v for v in nc.variables if nc.variables[v].ndim == 2][0]
    nc.variables['data'][:, 0] = m
    nc.variables['data'][: ,1] = labels
    nc.variables['data'][:, 1019:2035]/=(row_means[:, None])
    #nc.variables['data'][:, 0] = cos_sza
    #nc.variables['data'][:, 1] = cos_sounding
    print(f"Changes saved to: {normalized_file}")

'''


import netCDF4 as nc
import numpy as np


file_path = r'/home/Imran_p1/work/usnish/Final-nc/Final-nc/merged_final_output.nc'
ds = nc.Dataset(file_path, mode='r')

data = ds.variables['data'][:]
ds.close()

#Check for NaNs column-wise
nans_per_column = np.isnan(data).sum(axis=0)
total_nans = np.isnan(data).sum()

print("NaNs per column:")
print(nans_per_column)
print(f"Total NaNs: {total_nans}")
print(f"Original shape: {data.shape}")

valid = ~np.isnan(data).any(axis=1)
cleaned_data = data[valid]

print(f"Cleaned shape: {cleaned_data.shape}")
print(f"Rows removed: {data.shape[0] - cleaned_data.shape[0]}")


output_path = r'/home/Imran_p1/work/usnish/Final-nc/Final-nc/merged_cleaned.nc'
with nc.Dataset(output_path, 'w', format='NETCDF4') as ds_out:
   ds_out.createDimension('samples', cleaned_data.shape[0])
   ds_out.createDimension('features', cleaned_data.shape[1])
   
   data_var = ds_out.createVariable('data', 'f4', ('samples', 'features'))
   data_var[:, :] = cleaned_data
'''