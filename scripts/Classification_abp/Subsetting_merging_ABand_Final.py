#!/usr/bin/env python
# coding: utf-8


import h5py, numpy as np, glob, pandas as pd, matplotlib.pyplot as plt, pandas as pd, datetime as dt
import netCDF4 as nc4
from netCDF4 import date2num, Dataset

h=6.626*1e-34 #Js; Plancks constant
c=3.8*1e8 #ms; speed of light
# Define the data folder and load file paths

data_folder = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/ND/Nov ND'
filename = glob.glob(data_folder + r'/oco2_L2ABPND_49642a_231101_B11008r_231215033419.h5')
filename_Sc = glob.glob(data_folder + r'/oco2_L1bScND_49642a_231101_B11008r_231215012232.h5')


spectral_columns=1016
'''# Open L2Std file
fid = h5py.File(filename[0], 'r')

id_Std = fid['RetrievalHeader']['sounding_id'][:]
tim_Std = fid['RetrievalHeader']['retrieval_time_string'][:]
lat_Std = fid['RetrievalGeometry']['retrieval_latitude'][:]
lon_Std = fid['RetrievalGeometry']['retrieval_longitude'][:]

cloud_flag_abp = fid['PreprocessingResults']['cloud_flag_abp'][:]
cloud_flag_idp = fid['PreprocessingResults']['cloud_flag_idp'][:]
reduced_chi_squared = fid['PreprocessingResults']['reduced_chi_squared_o2_threshold_abp'][:]'''

#Open L2ABP file
file=filename[0]
fid=h5py.File(file, 'r')
id_abp = fid['SoundingGeometry']['sounding_id'][:]
tim_abp = fid['SoundingGeometry']['sounding_time_string'][:]
lat_abp = fid['SoundingGeometry']['sounding_latitude'][:]
lon_abp = fid['SoundingGeometry']['sounding_longitude'][:]
#pressure_abp=fid['ABandRetrieval']['surface_pressure_abp'][:]
cloud_flag_abp = fid['ABandRetrieval']['cloud_flag_abp'][:]
#cloud_flag_idp = fid['PreprocessingResults']['cloud_flag_idp'][:]



#reduced_chi_squared = fid['ABandRetrieval']['reduced_chi_squared_o2_threshold_abp'][:]


fid.close()

# Open L1bSc file
fid_2 = h5py.File(filename_Sc[0], 'r')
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

fid_2.close()




print(np.shape(a))



if np.all(cloud_flag_abp == 0):
    print("Array is all zeros.")
else:
    print("Array has non-zero elements.")


print(id_abp.shape)
print(id_Sc.shape)
print(lat_abp.shape)
#print(pressure_abp.shape)
#print(snrO2.shape)
print(lon_abp.shape)
print(lon_Sc.shape)
print(SZA_Sc.shape)
#print(SAA_Sc.shape)
print(cloud_flag_abp.shape)
#print(reduced_chi_squared.shape)
print(O2.shape)
print(tim_abp.shape)


#snr_O2 = np.full(id_abp.shape, np.nan)
SZA    = np.full(id_abp.shape, np.nan)
sounding_zenith=np.full(id_abp.shape,np.nan)
#SAA    = np.full(id_abp.shape, np.nan)
#press_abp=np.full(id_abp.shape,np.nan)

lambda_O2  = np.full((id_abp.shape[0], id_abp.shape[1], spectral_columns), np.nan)
O2_spectra = np.full_like(lambda_O2, np.nan)

# Looping through the 2D structure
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
                #val_press_abp=pressure_abp[index_1[0],index_1[1]]

#                snr_O2[j, i] = val_snr 
                SZA[j, i]    = val_SZA
                sounding_zenith[j,i] = val_sounding_zenith
                #press_abp[j,i]=val_press_abp
#                SAA[j, i]    = val_SAA 
            del(check,index_1,index_2,index_3,index_4)




#print("Total spectra:", np.prod(snr_O2.shape))
#print("Valid radiance spectra:", np.sum(~np.isnan(O2_spectra).all(axis=2)))
#print("NaNs in lambda:", np.isnan(lambda_O2).sum())



print(id_abp.shape)
print(lat_abp.shape)
#print(snr_O2.shape)
print(lon_abp.shape)
print(SZA.shape)
#print(SAA.shape)
print(sounding_zenith.shape)
print(cloud_flag_abp.shape)
#print(reduced_chi_squared.shape)
print(lambda_O2.shape)
print(O2_spectra.shape)
#print(press_abp.shape)


flat_id = id_abp.reshape(-1, 1)
flat_lat = lat_abp.reshape(-1, 1)
flat_lon = lon_abp.reshape(-1, 1)
#flat_snrO2 = snr_O2.reshape(-1, 1)
flat_SZA = SZA.reshape(-1, 1)
#flat_SAA = SAA.reshape(-1, 1)
flat_sounding_zenith=sounding_zenith.reshape(-1,1)
flat_cloud = cloud_flag_abp.reshape(-1, 1)
#flat_chi = reduced_chi_squared.reshape(-1, 1)
#flat_press=press_abp.reshape(-1,1)


# Flatten 3D arrays (2253, 8, 1016) → (18024, 1016)
flat_lambda = lambda_O2.reshape(-1, spectral_columns)
flat_radiance = O2_spectra.reshape(-1, spectral_columns)


tim_flat=tim_abp.reshape(-1)
print(np.shape(tim_flat))
tim= pd.to_datetime(tim_flat.astype(str))
tim=pd.DatetimeIndex(tim_flat.astype(str))



#print(np.shape(flat_id))
#print(np.shape(flat_lat))
#print(np.shape(flat_lon))
#print(np.shape(flat_snrO2))
print(np.shape(flat_SZA))
print(np.shape(flat_sounding_zenith))
#print(np.shape(flat_SAA))
print(np.shape(flat_cloud))
#print(np.shape(flat_chi))
print(np.shape(flat_lambda))
print(np.shape(flat_radiance))
#print(np.shape(flat_press))



out_2=np.concatenate((flat_SZA,flat_sounding_zenith,flat_cloud,flat_lambda,flat_radiance), axis=1)

'''tim=pd.to_datetime(tim_Std_2.astype(str))
tim=pd.DatetimeIndex(tim_Std_2.astype(str))'''
#tim= pd.to_datetime(tim_abp[:,0].astype(str))
#tim=pd.DatetimeIndex(tim_abp[:,0].astype(str))


df=pd.DataFrame(out_2)
df.set_index(tim,inplace=True)

#df.to_csv('oco2_L1bSc_L2ABP_SepND.csv',index=True)

n_row, n_col=out_2.shape
outfile=r'/home/Imran_p1/work/usnish/Full-Data/25.nc'
ncfile = nc4.Dataset(outfile,mode='w',format='NETCDF4')

time_dim = ncfile.createDimension('time', n_row)
time = ncfile.createVariable('time', np.float64, ('time',))
s1='hours since 1800-01-01'
time.units = s1
time.long_name = 'time'
time[:]=date2num(tim,s1)

column_dim = ncfile.createDimension('column', n_col)
# np.arange(0,n_col)

data_dim = ncfile.createDimension('data', 2)
data = ncfile.createVariable('data', np.float64,('time','column'))
data.units = 'column dependent'
data.long_name = 'data'
data[:,:]=out_2

ncfile.close()




print(df.head())


clear_index = np.where(flat_cloud[:, 0] == 0)[0][0]
cloudy_index = np.where(flat_cloud[:, 0] == 1)[0][0]


def plot_spectrum(index, sky_type, color):
    wavelengths = flat_lambda[index, :]
    intensity = flat_radiance[index, :]

    lat = flat_lat[index, 0]
    lon = flat_lon[index, 0]
    timestamp = tim[index]

    plt.figure(figsize=(9, 5))
    plt.plot(wavelengths, intensity, color=color)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Intensity (mW m⁻² nm⁻¹ sr⁻¹)")
    plt.title(f"{sky_type} Spectrum\nLat: {lat:.2f}, Lon: {lon:.2f}, Time: {timestamp}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(r'D:/Orbiting Carbon Observatory-2(SAC)/coudy_Sky_spectrum.png',dpi=300)
    plt.show()


plot_spectrum(clear_index, "Clear Sky", "green")

# --- Plot Cloudy-Sky ---
plot_spectrum(cloudy_index, "Cloudy Sky", "red")


'''


#spectrum

index = 100
wavelengths = flat_lambda[index, :]  # in nm
intensity = flat_radiance[index, :]   # in mW m⁻² nm⁻¹ sr⁻¹

plt.figure(figsize=(8, 5))
plt.plot(wavelengths, intensity, label=f"Spectrum index {index}")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Intensity (mW m⁻² nm⁻¹ sr⁻¹)")
plt.title("O₂ Spectral Intensity vs Wavelength")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
'''

