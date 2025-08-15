
"""
Created on Mon Jun 30 10:21:16 2025

@author: Imran_p1
"""
import numpy as np
import netCDF4 as nc
import matplotlib.pyplot as plt
import pandas as pd



infile =r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/merged_reg_norm.nc'
ds = nc.Dataset(infile, 'r')
data = ds.variables['data'][:]  


labels = data[:, 0:5]
wavelengths = data[:, 5:1021]
radiances = data[:, 1021:]
                 
        

valid = ~np.isnan(wavelengths[:, 0])

labels = labels[valid]
wavelengths = wavelengths[valid,:]
radiances = radiances[valid,:]
y=np.arange(0,wavelengths.shape[0])
'''
good=~np.isnan(flat_lambda[:,0])
x=flat_lambda[good,:]
y=np.arange(0,x.shape[0])
z=flat_radiance[good,:]
'''

plt.figure(dpi=300); plt.pcolormesh(np.arange(0,wavelengths.shape[1]),np.arange(0,wavelengths.shape[0]),radiances,vmin=0,vmax=1.5)
plt.colorbar(label='Radiance')
plt.xlabel('Wavelength Index')
plt.ylabel('Sample Index')
#plt.savefig('r.png',dpi=300)
plt.show()


fixed_wavelength = np.nanmedian(wavelengths, axis=0)


interp_radiances = np.empty(wavelengths.shape)
for i in range(wavelengths.shape[0]):
    interp_radiances[i,:] = np.interp(fixed_wavelength, wavelengths[i,:], radiances[i,:])
    
plt.figure(dpi=300); plt.pcolormesh(fixed_wavelength,np.arange(0,wavelengths.shape[0]),interp_radiances,vmin=0,vmax=1.5)
plt.colorbar(label='Radiance')
plt.xlabel('Wavelength')
plt.ylabel('Sample Index')

plt.savefig('regression_corrected.png',dpi=300)
plt.show()

#indices=np.argwhere(radiances>2)
#cols=indices[:,1]
#print(np.unique(cols))

wavelength_csv_path = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/fixed_wavelength.csv'
pd.DataFrame(fixed_wavelength, columns=['Wavelength']).to_csv(wavelength_csv_path, index=False)

print(f"Fixed wavelengths saved to CSV: {wavelength_csv_path}")


n_samples = interp_radiances.shape[0]
n_channels = interp_radiances.shape[1]
combined_data = np.zeros((n_samples, 5 + n_channels), dtype=np.float32)


combined_data[:, 0:5] = labels
combined_data[:, 5:] = interp_radiances


outfile = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/merged_reg_norm_inter.nc'
with nc.Dataset(outfile, 'w', format='NETCDF4') as out_ds:
    # Dimensions
    out_ds.createDimension('sample', n_samples)
    out_ds.createDimension('feature', 5 + n_channels)
    #out_ds.createDimension('feature', 3 + n_channels)
    out_ds.createDimension('channel', n_channels)

    data_var = out_ds.createVariable('data', 'f4', ('sample', 'feature'))
    #wavelength_var = out_ds.createVariable('wavelength', 'f8', ('channel',))

    data_var[:, :] = combined_data
    #wavelength_var[:] = fixed_wavelength

print(f"New NetCDF file saved: {outfile}")



