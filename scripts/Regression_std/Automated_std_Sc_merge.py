# -*- coding: utf-8 -*-
"""
Created on Thu Jul 31 20:01:23 2025

@author: Uddhav Sen
"""

import h5py, numpy as np, glob, os
import pandas as pd
from netCDF4 import Dataset, date2num


h = 6.626e-34  
c = 3.8e8      


L2_folder = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/L2Std/'
L1b_folder = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/L1bSc/'
out_folder = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/Regression-nc'


l2_files = glob.glob(os.path.join(L2_folder, '*.h5'))
l1b_files = glob.glob(os.path.join(L1b_folder, '*.h5'))

def parse_file_info(filename):
    parts = os.path.basename(filename).split('_')
    mode = parts[1][-2:]               
    orbit = parts[2]                   
    date = parts[3]                     
    return mode, orbit, date


matched_pairs = []
for l2 in l2_files:
    mode_l2, orbit_l2, date_l2 = parse_file_info(l2)
    if mode_l2 not in ['ND', 'GL']:
        continue

    for l1b in l1b_files:
        mode_l1b, orbit_l1b, date_l1b = parse_file_info(l1b)

        if (mode_l1b == mode_l2 and
            orbit_l1b == orbit_l2 and
            date_l1b == date_l2):
            matched_pairs.append((l2, l1b))
            break  # Only take first match



print(f"Total L2 files found: {len(l2_files)}")
print(f"Total L1b files found: {len(l1b_files)}")
print(f"✅ Matched L2-L1b pairs (ND/GL only): {len(matched_pairs)}")



for l2_file, l1b_file in matched_pairs:
    fid = h5py.File(l2_file, 'r')
    fid_2 = h5py.File(l1b_file, 'r')

    id_Std = fid['RetrievalHeader']['sounding_id'][:]
    tim_Std = fid['RetrievalHeader']['retrieval_time_string'][:]
    lat_Std = fid['RetrievalGeometry']['retrieval_latitude'][:]
    lon_Std = fid['RetrievalGeometry']['retrieval_longitude'][:]

    aod = fid['AerosolResults']['aerosol_total_aod'][:]
    brdf = fid['BRDFResults']['brdf_reflectance_o2'][:]
    Surf_press = fid['RetrievalResults']['surface_pressure_fph'][:]
    Surf_press_uncert = fid['RetrievalResults']['surface_pressure_uncert_fph'][:]

    id_Sc = fid_2['SoundingGeometry']['sounding_id'][:]
    tim_Sc = fid_2['SoundingGeometry']['sounding_time_string'][:]
    lat_Sc = fid_2['SoundingGeometry']['sounding_latitude'][:]
    lon_Sc = fid_2['SoundingGeometry']['sounding_longitude'][:]

    O2 = fid_2['SoundingMeasurements']['radiance_o2'][:]
    a = fid_2['InstrumentHeader']['dispersion_coef_samp'][:]
    sounding_zenith_Sc = fid_2['SoundingGeometry']['sounding_zenith'][:]
    SZA_Sc = fid_2['SoundingGeometry']['sounding_solar_zenith'][:]

    fid.close()
    fid_2.close()

    id_Sc_flat = id_Sc.flatten()
    tim_Sc_flat = tim_Sc.flatten()
    lat_Sc_flat = lat_Sc.flatten()
    lon_Sc_flat = lon_Sc.flatten()
    sza_sc_flat = SZA_Sc.flatten()
    szenith_flat = sounding_zenith_Sc.flatten()

    n_obs, n_pix = id_Sc.shape
    obs_idx_grid, pix_idx_grid = np.meshgrid(np.arange(n_obs), np.arange(n_pix), indexing='ij')
    obs_idx_flat = obs_idx_grid.flatten()
    pix_idx_flat = pix_idx_grid.flatten()

    matched_ids = []
    matched_aod = []
    matched_brdf = []
    matched_press = []
    matched_press_uncert = []
    matched_SZA = []
    matched_Soundingzenith = []
    matched_lambda = []
    matched_radiance = []

    spectral_columns = 1016

    for i in range(len(id_Std)):
        sid = id_Std[i]
        t = tim_Std[i]
        lat = lat_Std[i]
        lon = lon_Std[i]

        idx = np.where(
            (id_Sc_flat == sid) &
            (tim_Sc_flat == t) &
            (lat_Sc_flat == lat) &
            (lon_Sc_flat == lon)
        )[0]

        if len(idx) > 0:
            idx_use = idx[0]
            i_obs = obs_idx_flat[idx_use]
            j_pix = pix_idx_flat[idx_use]

            coeffs = a[0, j_pix, :]
            k = np.arange(spectral_columns)

            lam = 1e3 * (
                coeffs[0] + coeffs[1]*k + coeffs[2]*k**2 +
                coeffs[3]*k**3 + coeffs[4]*k**4 + coeffs[5]*k**5
            )

            with np.errstate(invalid='ignore', divide='ignore'):
                energy = O2[i_obs, j_pix, :] * (h * c / (lam * 1e-9))
                energy[(energy < 0) | ~np.isfinite(energy)] = np.nan

            matched_ids.append(sid)
            matched_aod.append(aod[i])
            matched_brdf.append(brdf[i])
            matched_press.append(Surf_press[i])
            matched_press_uncert.append(Surf_press_uncert[i])
            matched_SZA.append(sza_sc_flat[i])
            matched_Soundingzenith.append(szenith_flat[i])
            matched_lambda.append(lam)
            matched_radiance.append(energy)

    
    aod = np.array(matched_aod).reshape(-1, 1)
    brdf = np.array(matched_brdf).reshape(-1, 1)
    press = np.array(matched_press).reshape(-1, 1)
    press_uncert = np.array(matched_press_uncert).reshape(-1, 1)
    SZA = np.array(matched_SZA).reshape(-1, 1)
    Sounding_Zenith = np.array(matched_Soundingzenith).reshape(-1, 1)
    flat_lambda = np.array(matched_lambda)
    flat_radiance = np.array(matched_radiance)
    tim = pd.DatetimeIndex(tim_Std.astype(str))[np.isin(id_Std, matched_ids)]

    mask = (SZA[:, 0] < 75) & (Sounding_Zenith[:, 0] < 75)

    aod = aod[mask]
    brdf = brdf[mask]
    press = press[mask]
    press_uncert = press_uncert[mask]
    SZA = SZA[mask]
    Sounding_Zenith = Sounding_Zenith[mask]
    flat_lambda = flat_lambda[mask]
    flat_radiance = flat_radiance[mask]
    tim = tim[mask]

    sza_rad = np.deg2rad(SZA[:, 0])
    szenith_rad = np.deg2rad(Sounding_Zenith[:, 0])
    air_mass = (1 / np.cos(sza_rad)) + (1 / np.cos(szenith_rad))
    air_mass = air_mass.reshape(-1, 1)

    out = np.concatenate((aod, brdf, press, press_uncert, air_mass, flat_lambda, flat_radiance), axis=1)
    print("Before NaN removal:", out.shape)
    valid_mask = np.all(np.isfinite(out), axis=1)
    out_clean = out[valid_mask]
    tim_clean = tim[valid_mask]
    print("After NaN removal:", out_clean.shape)

    mode = parse_file_info(l2_file)[0][-2:]
    orbit = parse_file_info(l2_file)[1]
    date_code = parse_file_info(l2_file)[2]
    outname = f'Merged_{mode}_{orbit}_{date_code}.nc'
    outfile = os.path.join(out_folder, outname)

    n_row, n_col = out_clean.shape
    ncfile = Dataset(outfile, mode='w', format='NETCDF4')
    ncfile.createDimension('time', n_row)
    ncfile.createDimension('column', n_col)

    time = ncfile.createVariable('time', np.float64, ('time',))
    time.units = 'hours since 1800-01-01'
    time.long_name = 'time'
    time[:] = date2num(tim_clean, time.units)

    data = ncfile.createVariable('data', np.float64, ('time', 'column'))
    data.units = 'column dependent'
    data.long_name = 'aod, brdf, surface pressure, uncertainty, air mass, 1016 lambda, 1016 radiance'
    data[:, :] = out_clean

    ncfile.close()
    print(f"Saved NetCDF: {outfile}")
