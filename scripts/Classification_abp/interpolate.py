#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 30 10:21:16 2025

@author: Imran_p1
"""
import numpy as np
import netCDF4 as nc
import matplotlib.pyplot as plt


#infile = r'/home/Imran_p1/work/usnish/Full-Data/merged_nor_bal.nc'
infile = r'/home/Imran_p1/work/usnish/Jan/merged_without_Jul_bal_norm_200k.nc'
ds = nc.Dataset(infile, 'r')
data = ds.variables['data'][:]  

#cos_sza = data[:, 0]
#cos_sounding=data[:, 1]
m=data[:,0]
labels = data[:, 1].astype(int)
wavelengths = data[:, 3:1019]
radiances = data[:, 1019:2035]
                 
        

valid = ~np.isnan(wavelengths[:, 0])
#cos_sza = cos_sza[valid]
#cos_sounding=cos_sounding[valid]
m=m[valid]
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
#plt.savefig('o2_spectra_before_normal0.png',dpi=300)
plt.show()


fixed_wavelength = np.nanmedian(wavelengths, axis=0)


interp_radiances = np.empty(wavelengths.shape)
for i in range(wavelengths.shape[0]):
    interp_radiances[i,:] = np.interp(fixed_wavelength, wavelengths[i,:], radiances[i,:])
    
plt.figure(dpi=300); plt.pcolormesh(fixed_wavelength,np.arange(0,wavelengths.shape[0]),interp_radiances,vmin=0,vmax=1.5)
plt.colorbar(label='Radiance')
plt.xlabel('Wavelength')
plt.ylabel('Sample Index')

#plt.savefig('o2_sza500.png',dpi=300)
plt.show()

#indices=np.argwhere(radiances>2)
#cols=indices[:,1]
#print(np.unique(cols))

'''

outfile = r'/home/Imran_p1/work/usnish/Final-nc/Final-nc/balanced_normalised_interpolated.nc'
with nc.Dataset(outfile, 'w', format='NETCDF4') as out_ds:
    # Dimensions
    n_samples = interp_radiances.shape[0]
    n_channels = interp_radiances.shape[1]
    out_ds.createDimension('sample', n_samples)
    out_ds.createDimension('channel', n_channels)


    cos_sza_var = out_ds.createVariable('cos_sza', 'f4', ('sample',))
    label_var = out_ds.createVariable('label', 'i4', ('sample',))
    wavelength_var = out_ds.createVariable('wavelength', 'f8', ('channel',))
    radiance_var = out_ds.createVariable('radiance', 'f4', ('sample', 'channel'))


    cos_sza_var[:] = cos_sza
    label_var[:] = labels
    wavelength_var[:] = fixed_wavelength
    radiance_var[:, :] = interp_radiances

print(f"  New NetCDF file saved: {outfile}")'''
n_samples = interp_radiances.shape[0]
n_channels = interp_radiances.shape[1]
combined_data = np.zeros((n_samples, 2 + n_channels), dtype=np.float32)
#combined_data = np.zeros((n_samples, 3 + n_channels), dtype=np.float32)
#combined_data[:, 0] = cos_sza
#combined_data[:, 1] = cos_sounding
combined_data[:,0]=m
combined_data[:, 1] = labels
combined_data[:, 2:] = interp_radiances


outfile = '/home/Imran_p1/work/usnish/Jan/merged_without_Jul_bal_norm_inter_200k.nc'
with nc.Dataset(outfile, 'w', format='NETCDF4') as out_ds:
    # Dimensions
    out_ds.createDimension('sample', n_samples)
    out_ds.createDimension('feature', 2 + n_channels)
    #out_ds.createDimension('feature', 3 + n_channels)
    out_ds.createDimension('channel', n_channels)

    # Variables
    data_var = out_ds.createVariable('data', 'f4', ('sample', 'feature'))
    wavelength_var = out_ds.createVariable('wavelength', 'f8', ('channel',))

    # Assign data
    data_var[:, :] = combined_data
    wavelength_var[:] = fixed_wavelength

print(f"New NetCDF file saved: {outfile}")