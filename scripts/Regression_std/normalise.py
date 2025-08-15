import numpy as np
from netCDF4 import Dataset
import shutil

# === Input and output files
filename = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/merged_reg.nc'
normalized_file = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/merged_reg_norm.nc'


shutil.copyfile(filename, normalized_file)


with Dataset(filename, 'r') as ds:
    data = ds.variables['data'][:]

    labels = data[:, 0:5]

    wavelengths = data[:, 5:1021]         
    radiances = data[:, 1021:]       

    for i in range(data.shape[0]):
        row_wavelengths = wavelengths[i]
        row_radiance = radiances[i]

        band_indices = np.where((row_wavelengths >= 770.7) & (row_wavelengths <= 771.1))[0]
        if len(band_indices) == 0:
            continue  
        rad_cols = band_indices  
        mean_rad = np.mean(row_radiance[rad_cols])

        if mean_rad == 0:
            continue

        data[i, 1021:] = row_radiance / mean_rad


with Dataset(normalized_file, 'r+') as ds_out:
    ds_out.variables['data'][:, 0:5] = labels
    ds_out.variables['data'][:, 5:1021] = wavelengths
    ds_out.variables['data'][:, 1021:] = data[:, 1021:]

print(f"Final normalized NetCDF saved to: {normalized_file}")
