import h5py, numpy as np, glob, pandas as pd, matplotlib.pyplot as plt, pandas as pd, datetime as dt
import netCDF4 as nc4
from netCDF4 import date2num
data_folder='F:\EnSAC\oco-2_spectra\data'
filename=glob.glob(data_folder+'\oco2_L2Std'+'*_240614_B11205*.h5')
spectral_columns=1016
h=6.626*1e-34 #Js; Plancks constant
c=3.8*1e8 #ms; speed of light
# len(np.arange(0.757647, 0.772663,0.00001479))
# len(np.arange(1.590429, 1.621852,0.00003095))
# len(np.arange(2.042851,2.083442,0.00003999))
# steps in above are wrong

file=filename[0]
fid=h5py.File(file,'r')
id_Std=fid['RetrievalHeader']['sounding_id'][:]
tim_Std=fid['RetrievalHeader']['retrieval_time_string'][:]
lat_Std=fid['RetrievalGeometry']['retrieval_latitude'][:]
lon_Std=fid['RetrievalGeometry']['retrieval_longitude'][:]
xco2=fid['RetrievalResults']['xco2'][:]
xco2_uncert=fid['RetrievalResults']['xco2_uncert'][:]
col_co2=fid['RetrievalResults']['retrieved_co2_column'][:]
col_o2=fid['RetrievalResults']['retrieved_o2_column'][:]
del(fid)

# plt.plot(1e6*0.2095*col_co2[:]/col_o2[:],'k.',markersize=1)
# plt.plot(1e6*xco2[:],'.',markersize=2)
# diff=1e6*xco2[:]-1e6*0.20935*col_co2/col_o2 # 0.20935 -->this number is taken from OCO2-L2-ATBD
# plt.plot(diff,'.')

filename_Sc=glob.glob(data_folder+'\oco2_L1bSc*'+file[-37:-15]+'*.h5')
fid_2 =h5py.File(filename_Sc[0],'r')
id_Sc=fid_2['SoundingGeometry']['sounding_id'][:]
tim_Sc=fid_2['SoundingGeometry']['sounding_time_string'][:]
lat_Sc=fid_2['SoundingGeometry']['sounding_latitude'][:]
lon_Sc=fid_2['SoundingGeometry']['sounding_longitude'][:]
SZA_Sc=fid_2['SoundingGeometry']['sounding_solar_zenith'][:]
SAA_Sc=fid_2['SoundingGeometry']['sounding_solar_azimuth'][:]
#sounding_zenith_Sc=fid_2['SoundingGeometry']['sounding_zenith'][:]



SCO2=fid_2['SoundingMeasurements']['radiance_strong_co2'][:]
WCO2=fid_2['SoundingMeasurements']['radiance_weak_co2'][:]
O2=fid_2['SoundingMeasurements']['radiance_o2'][:]

#snrWCO2=fid_2['SoundingMeasurements']['snr_weak_co2_l1b'][:]
#snrSCO2=fid_2['SoundingMeasurements']['snr_strong_co2_l1b']
#snrO2=  fid_2['SoundingMeasurements']['snr_o2_l1b']



a=fid_2['InstrumentHeader']['dispersion_coef_samp'][:] #dimention 3, 8, 6 to be used to get correct wavelength
del(fid_2)

SCO2_spectra=np.ndarray((len(id_Std),spectral_columns))
SCO2_spectra[:]=np.nan
WCO2_spectra=SCO2_spectra.copy()
O2_spectra=  SCO2_spectra.copy()
lambda_SCO2= SCO2_spectra.copy()
lambda_WCO2= SCO2_spectra.copy()
lambda_O2=   SCO2_spectra.copy()

snr_SCO2=np.ndarray(len(id_Std)); 
snr_SCO2[:]=np.nan
snr_WCO2=    snr_SCO2.copy()
snr_O2=      snr_SCO2.copy()

SZA=         snr_SCO2.copy() #Solar Zenith Angle
SAA=         snr_SCO2.copy() #Solar Azimuth Angle
for j in range(0,len(id_Std)): #len(id_Std)
    index_1=np.argwhere(id_Std[j]==id_Sc)[0]
    index_2=np.argwhere(tim_Std[j]==tim_Sc)[0]
    index_3=np.argwhere(lat_Std[j]==lat_Sc)[0]
    index_4=np.argwhere(lon_Std[j]==lon_Sc)[0]
    
    check=(index_1==index_2) & (index_2==index_3) & (index_3==index_4)
    
    if sum(check)==2:                
        for k in range(0,spectral_columns):
            lambda_O2[j,k]=  1e3*(a[0,index_1[1],0]*(k**0)+a[0,index_1[1],1]*(k**1)+a[0,index_1[1],2]*(k**2)+a[0,index_1[1],3]*(k**3)+a[0,index_1[1],4]*(k**4)+a[0,index_1[1],5]*(k**5))
            lambda_WCO2[j,k]=1e3*(a[1,index_1[1],0]*(k**0)+a[1,index_1[1],1]*(k**1)+a[1,index_1[1],2]*(k**2)+a[1,index_1[1],3]*(k**3)+a[1,index_1[1],4]*(k**4)+a[1,index_1[1],5]*(k**5))
            lambda_SCO2[j,k]=1e3*(a[2,index_1[1],0]*(k**0)+a[2,index_1[1],1]*(k**1)+a[2,index_1[1],2]*(k**2)+a[2,index_1[1],3]*(k**3)+a[2,index_1[1],4]*(k**4)+a[2,index_1[1],5]*(k**5))
       
        SCO2_spectra[j,:]=SCO2[index_1[0],index_1[1],:]*(h*c/(lambda_SCO2[j,:]*1e-9)) #mW m-2 nm-1 sr-1
        WCO2_spectra[j,:]=WCO2[index_1[0],index_1[1],:]*(h*c/(lambda_WCO2[j,:]*1e-9)) #mW m-2 nm-1 sr-1
        O2_spectra[j,:]=  O2[index_1[0],index_1[1],:]*(h*c/(lambda_O2[j,:]*1e-9)) #mW m-2 nm-1 sr-1
        
        snr_SCO2[j]=snrSCO2[index_1[0],index_1[1]]
        snr_WCO2[j]=snrWCO2[index_1[0],index_1[1]]
        snr_O2[j]=  snrO2[index_1[0],index_1[1]]
        
        SZA[j]=  SZA_Sc[index_1[0],index_1[1]]
        SAA[j]=  SAA_Sc[index_1[0],index_1[1]]
    del(check,index_1,index_2,index_3,index_4)

if len(SCO2_spectra)>0:
    out=np.concatenate((id_Std[:,None],lat_Std[:,None],lon_Std[:,None],lambda_SCO2,
                        SCO2_spectra,lambda_WCO2,WCO2_spectra,lambda_O2,O2_spectra,
                        snr_SCO2[:,None],snr_WCO2[:,None],snr_O2[:,None],xco2[:,None]*10**6,
                        xco2_uncert[:,None]*10**6,col_co2[:,None],col_o2[:,None],SZA[:,None],SAA[:,None]), axis=1)
del(id_Std,lat_Std,lon_Std,xco2,col_co2,col_o2,id_Sc,tim_Sc,lat_Sc,lon_Sc,
    SCO2,WCO2,O2,SCO2_spectra,WCO2_spectra,O2_spectra,c,
    lambda_O2,lambda_SCO2,lambda_WCO2,snr_SCO2,snr_WCO2,snr_O2,
    SZA_Sc,SAA_Sc)

check=np.sum(np.isnan(out),axis=1)
index=check!=0
out_2=np.delete(out,index,axis=0)
tim_Std_2=np.delete(tim_Std,index,axis=0)
del(check,index)
# x=out[2225:2290,4067:4067+spectral_columns]
x=out_2[:,4067:4067+spectral_columns]
plt.imshow(x); plt.colorbar()
plt.figure()
x2=out_2[:,2035:2035+spectral_columns]
plt.imshow(x2); plt.colorbar()
plt.figure()
x3=out_2[:,3:3+spectral_columns]
plt.imshow(x3); plt.colorbar()

# tim=dt.datetime.strptime(tim_Std.astype(str),"%Y-%m-%dT%H:%M:%S.%fZ")
tim=pd.to_datetime(tim_Std_2.astype(str))
tim=pd.DatetimeIndex(tim_Std_2.astype(str))

df=pd.DataFrame(out_2)
df.set_index(tim,inplace=True)
# df=df2.join(df1,lsuffix='_caller')
# df.to_csv('oco2_L1bSc_L2Std.csv',index=True)

# i=1   
# lambda_SCO2=0.757633+i*1.75265*(10**-5)-(i**2)*2.91788*(10**-9)+(i**3)*3.29430*(10**-13)-(i**4)*2.72386*(10**-16)+(i**5)*7.66707*(10**-20)
n_row, n_col=out_2.shape
ncfile = nc4.Dataset('oco2_L1bSc_L2Std'+file[-30:-16]+'.nc',mode='w',format='NETCDF4')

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
