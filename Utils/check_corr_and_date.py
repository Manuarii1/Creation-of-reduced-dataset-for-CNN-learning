#%%

import xarray as xr
import numpy as np

ds = xr.open_dataset(r"D:\DATASET\ERA5\1986-2023_Cadarache\ERA5_combined_['specific_humidity', 'relative_humidity']_['1000']_lvldata.nc")

# filter time period between 1993 to 2022
ds = ds.sel(time=slice('1986-02-01', '2023-11-30'))

long = ds['longitude'].values
lat = ds['latitude'].values

longitude = 5.767
latitude = 43.680

idx = np.argmin(np.abs(long - longitude))
jdx = np.argmin(np.abs(lat - latitude))

r = ds['r'][:, idx, jdx,0]
q = ds['q'][:, idx, jdx,0]

# Agregate hourly data to daily datar
r = r.resample(time='D').mean(dim='time')
q = q.resample(time='D').mean(dim='time')

# r = r.dropna(dim='time')
# q = q.dropna(dim='time')

r = r.values
q = q.values

# check correlation between r and q
correlation = np.corrcoef(r.flatten(), q.flatten())[0, 1]
print(f"Correlation between r and q: {correlation:.4f}")

#%%
import numpy as np

data = np.load(r"C:\Users\MV276930\Desktop\THESE\PYTHON\SAMPLES\All_analysis_version_OK_opt_TR_allinone\CNN_Train_val_samples\Cadarache_Run\data_all_('1993', '2022').pkl", allow_pickle=True)

data_norm = np.array(data['data_norm'])
time = np.array(data['time'])

for i in range(0,len(data_norm)):
    print(len(time[i]))
    print(len(data_norm[i]))


data = np.load(r"C:\Users\MV276930\Desktop\THESE\PYTHON\SAMPLES\All_analysis_version_OK_opt_TR_allinone\CNN_Train_val_samples\Grenoble_Run\data_all_('2036', '2065').pkl",allow_pickle=True)    

data_norm = np.array(data['data_norm'])
time = np.array(data['time'])

for i in range(0,len(data_norm)):
    print(len(time[i]))
    print(len(data_norm[i]))
