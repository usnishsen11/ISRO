#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul 14 12:35:32 2025

@author: Imran_p1
"""


import h5py
import numpy as np
import glob
import pandas as pd
import os
import netCDF4 as nc4
from netCDF4 import date2num
import matplotlib.pyplot as plt

h = 6.626e-34  # Planck's constant
c = 3.8e8      # Speed of light
spectral_columns = 1016


#l1b_folder = r'/home/Imran_p1/work/usnish/Data/OCO2-Usnish/L1bSc'
l2abp_folder = r'/home/Imran_p1/work/usnish/Data/OCO2-Usnish/L2ABP'

l1b_folder =  r'/home/Imran_p1/work/usnish/Data/GL'
#l2abp_folder =r'/home/Imran_p1/work/usnish/Data/testl2'

l1b_files = sorted(glob.glob(os.path.join(l1b_folder, 'oco2_L1bSc*.h5')))
l2abp_files = sorted(glob.glob(os.path.join(l2abp_folder, 'oco2_L2ABP*.h5')))

def extract_key(filepath):
    base = os.path.basename(filepath)
    parts = base.split('_')
    mode = parts[1][-2:]     # ND or GL
    orbit_date = "_".join(parts[2:4])
    return f"{mode}_{orbit_date}"

l1b_dict = {extract_key(f): f for f in l1b_files}
matched_pairs = [(l1b_dict[extract_key(f2)], f2) for f2 in l2abp_files if extract_key(f2) in l1b_dict]

print(f"\nMatched {len(matched_pairs)} ND/GL file pairs.")

for i, (filename_Sc, filename) in enumerate(matched_pairs):
    print(f"\n Processing matched pair {i+1}")
    print("L1bSc:", os.path.basename(filename_Sc))
    print("L2ABP:", os.path.basename(filename))
    
    with h5py.File(filename, 'r') as fid:
        id_abp = fid['SoundingGeometry']['sounding_id'][:]
        tim_abp = fid['SoundingGeometry']['sounding_time_string'][:]
        lat_abp = fid['SoundingGeometry']['sounding_latitude'][:]
        lon_abp = fid['SoundingGeometry']['sounding_longitude'][:]
        cloud_flag_abp = fid['ABandRetrieval']['cloud_flag_abp'][:]
        #reduced_chi_squared = fid['ABandRetrieval']['reduced_chi_squared_o2_threshold_abp'][:]

    with h5py.File(filename_Sc, 'r') as fid_2:
        id_Sc = fid_2['SoundingGeometry']['sounding_id'][:]
        tim_Sc = fid_2['SoundingGeometry']['sounding_time_string'][:]
        lat_Sc = fid_2['SoundingGeometry']['sounding_latitude'][:]
        lon_Sc = fid_2['SoundingGeometry']['sounding_longitude'][:]
        SZA_Sc = fid_2['SoundingGeometry']['sounding_solar_zenith'][:]
        #SAA_Sc = fid_2['SoundingGeometry']['sounding_solar_azimuth'][:]
        O2 = fid_2['SoundingMeasurements']['radiance_o2'][:]
        #snrO2 = fid_2['SoundingMeasurements']['snr_o2_l1b'][:]
        a = fid_2['InstrumentHeader']['dispersion_coef_samp'][:]
        sounding_zenith_Sc=fid_2['SoundingGeometry']['sounding_zenith'][:]
        
        
        
    #snr_O2 = np.full(id_abp.shape, np.nan)
    SZA = np.full(id_abp.shape, np.nan)
    sounding_zenith=np.full(id_abp.shape,np.nan)
    #SAA = np.full(id_abp.shape, np.nan)
    lambda_O2 = np.full((*id_abp.shape, spectral_columns), np.nan)
    O2_spectra = np.full_like(lambda_O2, np.nan)
    
    for j in range(id_abp.shape[0]):
        for i in range(id_abp.shape[1]):
            index_1 = np.argwhere(id_abp[j, i] == id_Sc)
            index_2 = np.argwhere(tim_abp[j, i] == tim_Sc)
            index_3 = np.argwhere(lat_abp[j, i] == lat_Sc)
            index_4 = np.argwhere(lon_abp[j, i] == lon_Sc)


            if (
                len(index_1) > 0 and len(index_2) > 0 and
                len(index_3) > 0 and len(index_4) > 0
            ):

                index_1 = index_1[0]
                index_2 = index_2[0]
                index_3 = index_3[0]
                index_4 = index_4[0]

                check = (index_1 == index_2) & (index_2 == index_3) & (index_3 == index_4)
                if check.all():
                    for k in range(spectral_columns):
                        lambda_O2[j, i, k] = 1e3 * (
                            a[0, index_1[1], 0] * (k ** 0) +
                            a[0, index_1[1], 1] * (k ** 1) +
                            a[0, index_1[1], 2] * (k ** 2) +
                            a[0, index_1[1], 3] * (k ** 3) +
                            a[0, index_1[1], 4] * (k ** 4) +
                            a[0, index_1[1], 5] * (k ** 5)
                        )

                    with np.errstate(invalid='ignore', divide='ignore'):
                        radiance = O2[index_1[0], index_1[1], :] * (h * c / (lambda_O2[j, i, :] * 1e-9))

                    # Replace negative or invalid radiance with NaN
                    radiance[(radiance < 0) | ~np.isfinite(radiance)] = np.nan
                    O2_spectra[j, i, :] = radiance

    #               val_snr = snrO2[index_1[0], index_1[1]]
                    val_SZA = SZA_Sc[index_1[0], index_1[1]]
    #               val_SAA = SAA_Sc[index_1[0], index_1[1]]
                    val_sounding_zenith=sounding_zenith_Sc[index_1[0], index_1[1]]

    #                snr_O2[j, i] = val_snr 
                    SZA[j, i]    = val_SZA
                    sounding_zenith[j,i] = val_sounding_zenith
    #                SAA[j, i]    = val_SAA 
                del(check,index_1,index_2,index_3,index_4)

    
    flat_id = id_abp.reshape(-1, 1)
    flat_lat = lat_abp.reshape(-1, 1)
    flat_lon = lon_abp.reshape(-1, 1)
    #flat_snrO2 = snr_O2.reshape(-1, 1)
    flat_SZA = SZA.reshape(-1, 1)
    #flat_SAA = SAA.reshape(-1, 1)
    flat_sounding_zenith=sounding_zenith.reshape(-1,1)
    flat_cloud = cloud_flag_abp.reshape(-1, 1)
    #flat_chi = reduced_chi_squared.reshape(-1, 1)

    
    flat_lambda = lambda_O2.reshape(-1, spectral_columns)
    flat_radiance = O2_spectra.reshape(-1, spectral_columns)


    tim_flat=tim_abp.reshape(-1)
    print(np.shape(tim_flat))
    tim= pd.to_datetime(tim_flat.astype(str))
    tim=pd.DatetimeIndex(tim_flat.astype(str))

    out_2 = np.concatenate((
        flat_SZA,flat_sounding_zenith,flat_cloud,
        flat_lambda, flat_radiance), axis=1)

    df = pd.DataFrame(out_2)
    df.set_index(tim, inplace=True)
    
    suffix = os.path.basename(filename).split('_')[2] + '_' + os.path.basename(filename).split('_')[3]
    mode = 'ND' if 'ND' in filename else 'GL'
    #csv_name = f'oco2_L1bSc_L2ABP_{suffix}_{mode}.csv'
    nc_name = f'/home/Imran_p1/work/usnish/Jan_Jul_nc/oco2_L1bSc_L2ABP_{suffix}_{mode}.nc'

    #df.to_csv(csv_name, index=True)
    #print(f"Saved CSV: {csv_name}")

    # Save NetCDF
    n_row, n_col = out_2.shape
    ncfile = nc4.Dataset(nc_name, mode='w', format='NETCDF4')
    time_dim = ncfile.createDimension('time', n_row)
    time_var = ncfile.createVariable('time', np.float64, ('time',))
    time_units = 'hours since 1800-01-01'
    time_var.units = time_units
    time_var[:] = date2num(tim.to_pydatetime(), time_units)

    col_dim = ncfile.createDimension('column', n_col)
    data = ncfile.createVariable('data', np.float64, ('time', 'column'))
    data[:, :] = out_2
    ncfile.close()

    print(f"Saved NetCDF: {nc_name}")

    '''# Plot first example spectrum
    try:
        wavelengths = lambda_O2[1, 1, :]
        intensity = O2_spectra[1, 1, :]
        plt.figure(figsize=(8, 5))
        plt.plot(wavelengths, intensity, label="Spectrum")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Intensity (mW m⁻² nm⁻¹ sr⁻¹)")
        plt.title("O₂ Spectral Intensity vs Wavelength")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()
    except:
        print("Skipping plot due to invalid data.")'''
        
'''
    for j in range(id_abp.shape[0]):
        for i_ in range(id_abp.shape[1]):
            index_1 = np.argwhere(id_abp[j, i] == id_Sc)
            index_2 = np.argwhere(tim_abp[j, i] == tim_Sc)
            index_3 = np.argwhere(lat_abp[j, i] == lat_Sc)
            index_4 = np.argwhere(lon_abp[j, i] == lon_Sc)
            try:
                idx = np.where(id_Sc == id_abp[j, i_])
                if len(idx[0]) == 0:
                    continue
                ii0, ii1 = idx[0][0], idx[1][0]
                for k in range(spectral_columns):
                    lambda_O2[j, i_, k] = 1e3 * sum(
                        a[0, ii1, d] * (k ** d) for d in range(6)
                    )
                with np.errstate(invalid='ignore', divide='ignore'):
                    rad = O2[ii0, ii1, :] * (h * c / (lambda_O2[j, i_, :] * 1e-9))
                    
                rad[(rad < 0) | ~np.isfinite(rad)] = np.nan
                O2_spectra[j, i_, :] = rad
                
                #snr_O2[j, i_] = snrO2[ii0, ii1] if snrO2[ii0, ii1] 
                SZA[j, i_] = SZA_Sc[ii0, ii1] 
                val_sounding_zenith=sounding_zenith_Sc[index_1[0], index_1[1]]
                #SAA[j, i_] = SAA_Sc[ii0, ii1] if SAA_Sc[ii0, ii1] 
            except:
                continue
'''
