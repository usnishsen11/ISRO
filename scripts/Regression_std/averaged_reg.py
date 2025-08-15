"""
Created on Wed Jul 16 12:44:08 2025

@author: Imran_p1
"""

import netCDF4 as nc
import numpy as np

input_file = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/merged_reg_norm_inter.nc' 
ds_in = nc.Dataset(input_file, 'r')

radiance = ds_in['data'][:,5:]  
labels = ds_in['data'][:,0:5]

n_samples = radiance.shape[0]

averaged_rows = []
for i in range(0, radiance.shape[1], 10):
    chunk = radiance[:, i:i+10]
    avg = np.mean(chunk, axis=1)  
    averaged_rows.append(avg)

averaged_data = np.stack(averaged_rows, axis=1)  

combined = np.column_stack((labels, averaged_data))

output_file = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/merged_reg_norm_inter_avg.nc'
ds_out = nc.Dataset(output_file, 'w', format='NETCDF4')



ds_out.createDimension('sample', n_samples)
ds_out.createDimension('feature', 107)  

out_var = ds_out.createVariable('features', 'f4', ('sample', 'feature'))
data_var = ds_out.createVariable('data', 'f4', ('sample', 'feature'))
data_var[:, :] = combined



ds_in.close()
ds_out.close()

print(f"Averaged data with metadata saved to: {output_file}")







