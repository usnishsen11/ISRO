# -*- coding: utf-8 -*-
"""
Created on Wed Aug  6 09:01:56 2025

@author: Uddhav Sen
"""
import numpy as np
from netCDF4 import Dataset
import h5py, glob


filename = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/merged_reg_norm_inter_avg.nc'
ds=Dataset(filename,'r')

aod=ds['data'][:,0:1]
m=ds['data'][:,4:5]
radiance=ds['data'][:,5:]

new_data = np.hstack((aod,m, radiance))

output=r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/aod_final.nc'
new_ds = Dataset(output, 'w', format='NETCDF4')

num_samples, num_features = new_data.shape
new_ds.createDimension('sample', num_samples)
new_ds.createDimension('feature', num_features)

data_var = new_ds.createVariable('data', 'f4', ('sample', 'feature'))
data_var[:, :] = new_data


new_ds.close()

print(f"NetCDF file created: {output}")