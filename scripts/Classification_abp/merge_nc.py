#!/usr/bin/env python
# coding: utf-8


# In[5]:

'''
import numpy as np
from netCDF4 import Dataset
import os

# Path to your NetCDF files
base_path = r'/home/Imran_p1/work/usnish/Final-nc/Final-nc/merged_final_output.nc'

# Collect all first column values
first_col_values = []

with Dataset(base_path, 'r') as nc:
        # Auto-select the first 2D variable
  var_name = [v for v in nc.variables if nc.variables[v].ndim >= 2][0]
  data = nc.variables[var_name][:]
        
        # Get the first column
  first_col = data[:,1]
  first_col_values.append(first_col)

# Concatenate all and compute mean
all_values = np.concatenate(first_col_values)
#mean_val = np.nanmean(all_values)

print("Mean of the first column across all 11 files:", all_values)


# In[ ]:
import numpy as np
from netCDF4 import Dataset

# Path to your original NetCDF file
filename = r'/home/Imran_p1/work/usnish/Final-nc/Final-nc/merged_final_output.nc'


with Dataset(filename, 'r') as nc:
    var_name = [v for v in nc.variables if nc.variables[v].ndim == 2][0]
    data = nc.variables[var_name][:]

       # Column 0 = SZA (can include negatives)
    sza_deg = data[:, 0]
    cos_sza = np.cos(np.deg2rad(sza_deg))

       # Compute Ic mean from columns 867 to 898 (inclusive)
    row_means = np.mean(data[:, 867:899], axis=1)

    print("Computed cos(SZA) and Ic row means.")


import shutil
from netCDF4 import Dataset

# Copy original file to make a normalized version
original_file = r'/home/Imran_p1/work/usnish/Final-nc/Final-nc/merged_final_output.nc'
normalized_file = r'/home/Imran_p1/work/usnish/Final-nc/Final-nc/merged-nc-normalized.nc'

shutil.copyfile(original_file, normalized_file)

with Dataset(normalized_file, 'r+') as nc:
    # Access the main 2D variable
    var_name = [v for v in nc.variables if nc.variables[v].ndim == 2][0]

    # Normalize columns 1017 to 2033 using Ic mean
    nc.variables[var_name][:, 1018:2034] /= row_means[:, None]

    # Replace column 0 (SZA) with cos(SZA)
    nc.variables[var_name][:, 0] = cos_sza

    print(f"Normalized columns 1017–2033 using Ic mean and replaced column 0 with cos(SZA).")
    print(f"Changes saved to: {normalized_file}")
'''

import netCDF4 as nc
import numpy as np
import os

merged_data = []

# Loop through files 1.nc to 24.nc
for i in range(1, 25):
    file_name = f"/home/Imran_p1/work/usnish/Full-Data/{i}.nc"
    print(f"\nProcessing file: {file_name}")
    ds = nc.Dataset(file_name, 'r')
    data = ds.variables['data'][:]
    print(f"Original shape: {data.shape}")
    clean_data = data[~np.isnan(data).any(axis=1)]
    print(f"Cleaned shape: {clean_data.shape}")
    merged_data.append(clean_data)
    ds.close()


final_merged_data = np.concatenate(merged_data, axis=0)
print(f"\nFinal merged data shape: {final_merged_data.shape}")

output_file = "/home/Imran_p1/work/usnish/Full-Data/merged.nc"
with nc.Dataset(output_file, 'w', format='NETCDF4') as ds_out:
    # Define dimensions
    ds_out.createDimension('samples', final_merged_data.shape[0])
    ds_out.createDimension('features', final_merged_data.shape[1])
   
    # Create variable
    data_var = ds_out.createVariable('data', 'f4', ('samples', 'features'))
    data_var[:, :] = final_merged_data

print(f"\nMerged cleaned file saved as: {output_file}")