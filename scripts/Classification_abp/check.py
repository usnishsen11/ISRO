#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul  3 11:34:23 2025

@author: Imran_p1
"""

import numpy as np
from netCDF4 import Dataset
import h5py, glob


filename = r'D:/Orbiting Carbon Observatory-2(SAC)/Data/Final-Data/aod_final.nc'
#filename = glob.glob(r'/home/Imran_p1/work/usnish/oco2_L2DiaGL_45271a_230104_B11008r_230215124749.h5')
#file=filename[0]
#fid=h5py.File(file, 'r')
ds=Dataset(filename,'r')

with Dataset(filename, 'r') as nc:
    var_name = [v for v in nc.variables if nc.variables[v].ndim >= 2][0]
    data = nc.variables[var_name][:]
    selected_columns = data[:, 1018:2003]
    #row_means = np.mean(selected_columns, axis=1)
    values=np.concatenate(selected_columns)

    print(values)
