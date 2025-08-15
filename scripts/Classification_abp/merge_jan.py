#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 17 15:51:50 2025

@author: Imran_p1
"""
import netCDF4 as nc
import numpy as np
import os
from glob import glob

folder_path = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/Regression-nc'
merged_data = []

nc_files = sorted(glob(os.path.join(folder_path, '*.nc')))

print(f"Found {len(nc_files)} files.")

for file_path in nc_files:
    print(f"\nProcessing file: {file_path}")
    ds = nc.Dataset(file_path, 'r')
    data = ds.variables['data'][:]  
    print(f"Original shape: {data.shape}")
    clean_data = data[~np.isnan(data).any(axis=1)]
    print(f"Cleaned shape: {clean_data.shape}")
    merged_data.append(clean_data)
    del(clean_data)
    ds.close()


final_merged_data = np.concatenate(merged_data, axis=0)
print(f"\nFinal merged data shape: {final_merged_data.shape}")

output_file = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/merged_reg.nc'
with nc.Dataset(output_file, 'w', format='NETCDF4') as ds_out:
    ds_out.createDimension('samples', final_merged_data.shape[0])
    ds_out.createDimension('features', final_merged_data.shape[1])
   
    data_var = ds_out.createVariable('data', 'f4', ('samples', 'features'))
    data_var[:, :] = final_merged_data

print(f"\n Merged cleaned file saved as: {output_file}")
