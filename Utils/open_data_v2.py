#%%
import pandas as pd
import xarray as xr
import numpy as np
import os

class TextColor:
    BLACK = '\033[30m'
    RED = '\033[31m'
    GREEN = '\033[32m'
    YELLOW = '\033[33m'
    BLUE = '\033[34m'
    MAGENTA = '\033[35m'
    CYAN = '\033[36m'
    WHITE = '\033[37m'
    BOLD = '\033[1m'
    RESET = '\033[0m'  # Reset to default color

class open_data:

    # def __init__(self, input_path, site, lon, lat, period, agregate_daily, calculate_daily_tmax_min, calculate_daily_rain_max, calculate_daily_rain_cumu, calculation_gradient_pressure_level_used,
                #  filter_event_from_pr_file=False, event_from_pr_file=None):
        
    def __init__(self, input_path, site, lon, lat, period, agregate_daily, calculate_daily_tmax_min, calculate_daily_rain_max, calculate_daily_rain_cumu, calculation_gradient_pressure_level_used,
                 list_var, source_dataset='ERA5', filter_event_from_pr_file=False, event_from_pr_file=None):
        
        self.input_path = input_path
        self.site = site
        self.lon = lon
        self.lat = lat
        self.period = period
        self.calculate_daily_tmax_min = calculate_daily_tmax_min
        self.calculate_daily_rain_max = calculate_daily_rain_max
        self.calculate_daily_rain_cumu = calculate_daily_rain_cumu
        self.list_var = list_var
        self.source_dataset=source_dataset
        self.agregate_daily = agregate_daily
        self.calculation_gradient_pressure_level_used = calculation_gradient_pressure_level_used
        self.filter_event_from_pr_file = filter_event_from_pr_file
        self.event_from_pr_file = event_from_pr_file
        
    #=======================#
    #        UTILS          #
    #=======================#
    
    def print_coord_data_and_name(self, name_var, message, idx, jdx, data):
        print(f'---------{name_var}---------')
        print(message)
        for coords_name in data.coords:

            if 'lat' in coords_name.lower():
                lat_coords_name = coords_name
            if 'lon' in coords_name.lower():
                lon_coords_name = coords_name 

        # Extract the coordinate values and convert to float64 for consistent rounding
        lon_values = data.coords[lon_coords_name].values.astype(np.float64)
        lat_values = data.coords[lat_coords_name].values.astype(np.float64)

        # Round the values
        rounded_lon = np.round(lon_values, 2)
        rounded_lat = np.round(lat_values, 2)

        # Print the rounded values
        print(f"Extract data coordinate --> lon : {rounded_lon} (idx : {idx}), lat : {rounded_lat} (jdx : {jdx})")

        print('_________________________')
    
    def get_coordinates_table(self, lat, lon, ds):
        for var_name, var in ds.variables.items():

            if 'lat' in var_name.lower():
                lat_data = np.array(var)

            if 'lon' in var_name.lower():
                lon_data = np.array(var)

        for var_name, var in ds.sizes.items():

            if 'lat' in var_name.lower():
                lat_name= var_name

            elif 'y' in var_name.lower() and len(var_name) == 1:
                lat_name=var_name

            if 'lon' in var_name.lower():
                lon_name= var_name

            elif 'x' in var_name.lower() and len(var_name) == 1:
                lon_name=var_name

        idx, jdx = self.get_index(lon, lat, lon_data, lat_data)

        return idx, jdx, lat_name, lon_name

    def get_index(self, longitude, latitude, long, lat):
        # !! This function allow to get the index where the site is locate in lat and long !! #

        if len(lat.shape) > 1 and len(long.shape) > 1:
            # Calculate the absolute differences for latitude
            Dlat = np.abs(lat - latitude)

            # Initialize arrays to store minimum values and their indices
            Min = np.zeros(lat.shape[1])
            I = np.zeros(lat.shape[1], dtype=int)

            # Find the minimum difference for each column in latitude
            for i in range(lat.shape[1]):
                Min[i] = np.min(Dlat[:, i])
                indices = np.where(Dlat[:, i] == Min[i])[0]
                if len(indices) == 1:
                    I[i] = indices[0]

            # Create an array for the corresponding longitude values
            X1 = long[I, np.arange(long.shape[1])]

            # Calculate the absolute differences for longitude
            Dlon = np.abs(X1 - longitude)
            min_lon_index = np.argmin(Dlon)

            # Determine the final indices
            idx, jdx = I[min_lon_index], min_lon_index

            print(f'pixel long: {np.round(long[idx, jdx].astype(np.float64),2)}, pixel lat: {np.round(lat[idx, jdx].astype(np.float64),2)})')

            return idx, jdx
            
        else:

            idx = np.argmin(np.abs(long - longitude))
            jdx = np.argmin(np.abs(lat - latitude))
            
            print(f'pixel long: {np.round(long[idx].astype(np.float64),2)}, pixel lat: {np.round(lat[jdx].astype(np.float64),2)})')

            return idx, jdx
    
    def calc_wind_dir(self, uu, vv):
        
       # Calcul de la direction du vent en degrés
        dir = 90 - np.rad2deg(np.arctan2(-vv, -uu))

        if len(np.shape(uu))==1 and len(np.shape(vv))==1:
            
            mask = np.array(dir <= 0)
            if np.any(mask):
                dir[mask] += 360

            calm_mask = (np.asanyarray(uu) == 0.) & (np.asanyarray(vv) == 0.)

            # np.any check required for legacy numpy which treats 0-d False boolean index as zero
            if np.any(calm_mask):
                dir[calm_mask] = 0.
        
        else:
            
            if dir <=0:
                dir += 360
            
        return dir
       
    def yamartino_std(self, dir, dir_mean):
        # Convert wind directions to radians
        dir_rad = np.deg2rad(dir)

        # Calculate the sine and cosine of the differences
        sa = np.nanmean(np.sin(dir_rad))
        ca = np.nanmean(np.cos(dir_rad))

        print(sa,ca)

        e = np.sqrt(1-(sa**2+ca**2))

        # Calculate the standard deviation using the Yamartino method
        std_yamartino = np.arcsin(e) * (1+((2/np.sqrt(3))-1)*e**3)

        print(np.rad2deg(std_yamartino))

        # Convert the result to degrees
        return np.rad2deg(std_yamartino)
    
    #=======================#
    #      GENERATOR        #
    #=======================#
    
    def open_data(self):

        directory = self.input_path
        """
        Generate a dataset, with all the ERA5 data contain in the specify directory (folder).
        Also for MAR model.
        """
        print(TextColor.CYAN + TextColor.BOLD +'___________Opening data and creating dataset...___________' + TextColor.RESET)
        if directory:
            
            files = [f for f in os.listdir(directory) if f.endswith('.nc')]
            self.data_all = pd.DataFrame(columns=['Variable', 'name', 'data_norm', 'data_norm_centree', 'data', 'time'])
            # t, t2, uu, vv, sp = None, None, None, None, None
            pr = 0
            var_num = 0
            
            # Open each file and store datasets in a list
            datasets = [xr.open_dataset(os.path.join(directory, file_name)) for file_name in files]
            
            # # Ensure consistent data types for latitude and longitude
            # for open_file in datasets:

            #     for coord in ['latitude', 'longitude']:
            #         if coord in open_file.coords and open_file.coords[coord].dtype != 'float32':
            #             open_file.coords[coord] = open_file.coords[coord].astype('float32')

            for i, open_file in enumerate(datasets):
                # print(open_file)
                # print(open_file['expver'])
                # print('\n')
                for coord in ['latitude', 'longitude']:
                    if coord in open_file.coords and open_file.coords[coord].dtype != 'float32':
                        open_file.coords[coord] = open_file.coords[coord].astype('float32')
                
                for var_name, var in open_file.variables.items():
                    if len(open_file[var_name].dims) > 2:
                        open_file[var_name] = open_file[var_name].squeeze()
                        
                if 'pressure_level' in open_file.variables and 'pressure_level' in open_file.dims:
                    if open_file.dims['pressure_level'] == 1:
                        # open_file = open_file.squeeze('pressure_level')
                        datasets[i] = datasets[i].drop_vars('pressure_level')
                        
                if 'expver' in open_file.variables and 'expver' in open_file.dims:
                    datasets[i] = datasets[i].isel({'expver':int(0)})
                    datasets[i] = datasets[i].drop_vars('expver')
                elif 'expver' in open_file.variables and 'expver' not in open_file.dims:
                    datasets[i] = datasets[i].drop_vars('expver')
            
            # Merge datasets
            ds = xr.merge(datasets)

            # Get index i and j from lat and lon of site, to obtain time series
            idx, jdx, lat_name, lon_name = self.get_coordinates_table(self.lat,self.lon,ds) 
            
            # <------------>Filter specific period range<-----------> #
            
            if self.period is not None:
                for dims_name,dim in ds.sizes.items():
                    if 'time' in dims_name:
                        ds = ds.sel({dims_name : slice(self.period[0], self.period[1])})
                        if pr == 0: 
                            print(f'Date selected from {ds[dims_name][0].values} to {ds[dims_name][-1].values}')
                            pr = 1
            # <-----------------------------------------------------> #
            
            if self.filter_event_from_pr_file and self.event_from_pr_file is not None:
                if os.path.exists(self.event_from_pr_file):
                    pr_event = np.load(self.event_from_pr_file, allow_pickle=True)
                    # Convert pr_event to a set of strings for faster comparison
                    pr_event_days = set(pd.to_datetime(pr_event).strftime('%Y-%m-%d'))
                    
                    # Filter the dataset to exclude times in pr_event
                    for dims_name, dim in ds.sizes.items():
                        if 'time' in dims_name:
                            # Convert hourly timestamps to daily strings
                            ds_days = pd.to_datetime(ds[dims_name].values).strftime('%Y-%m-%d')
                            # Keep only times not in pr_event_days
                            mask = ~np.isin(ds_days, list(pr_event_days))
                            ds = ds.sel({dims_name: mask})
                            print(f"Filtered dataset to exclude events, shape is now {np.shape(ds[dims_name])}.")
                else:
                    raise FileNotFoundError(f"Event file {self.event_from_pr_file} not found.")
                
            
            
            #----------|Second loop for all variable open file|-----------
            # for var_name, var in ds.variables.items():

            #     if len(ds[var_name].dims) > 2:

            #         var_num = len(self.data_all['Variable'])+1

            # if 'expver' in ds.variables and 'expver' in ds.dims:
               # ds = ds.isel({lat_name: jdx, lon_name: idx, 'expver':int(0)})
            # else:
            
            ds = ds.isel({lat_name: jdx, lon_name: idx})
            print('latitutde', ds)
            # ds[var_name]= ds[var_name].squeeze()
            
            for var_name, var in ds.variables.items():

                if 'description' in ds[var_name].attrs:
                    ds[var_name].attrs['long_name'] = ds[var_name].attrs['description']

            if 'cad' in self.site.lower():
                
                if 'wind_speed_10m' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1
    
                    if self.source_dataset == 'ERA5':
                    
                        uu, vv = ds['u10'].squeeze(), ds['v10'].squeeze()
                    
                    elif self.source_dataset == 'MAR':
                        
                        uu, vv = ds['UVz'].isel({'u_v':int(0)}).squeeze(),  ds['UVz'].isel({'u_v':int(1)}).squeeze()
                        
                    if self.agregate_daily:
                        uu = uu.resample(time='D').mean(dim='time')
                        vv = vv.resample(time='D').mean(dim='time')
                    
                    print(uu.shape, vv.shape)
                        
                    #...............Wind speed................
                    
                    speed = np.sqrt(uu**2 + vv**2)
                    print(speed.shape)

                    # #------------->Stat<-------------
                    # uu_mean, vv_mean = np.nanmean(uu), np.nanmean(vv)
                    # speed_mean = np.sqrt(uu_mean**2 + vv_mean**2)
                    # speed_std = np.sqrt(np.nanmean((speed - speed_mean)**2))
                    # #<------------------------------>
                    
                    ds['wind_speed_10m'] = speed
                    data = ds['wind_speed_10m']

                    message=f"var {var_num}, calculate wind_speed_10m in m/s"
                    self.print_coord_data_and_name('wind_speed_10m',message,idx,jdx,uu)
                    
                    data = data.dropna(dim='time') # Drop NaN because time was not resample, so it means that data is put daily but hourly is keepen and must be filled by NaN, so drop it !
                    time = np.array(data['time'])

                    new_row = pd.DataFrame({
                        'Variable': ['wind_speed_10m in m/s'],
                        'name': ['wind_speed_10m'],
                        'data_norm': [np.array((data-np.nanmin(data))/(np.nanmax(data)-np.nanmin(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        # 'data_norm_centree': [np.array((data-speed_mean)/(speed_std))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'wind_dir_10m' in self.list_var:
                                
                    var_num = len(self.data_all['Variable'])+1
                                    
                    if self.source_dataset == 'ERA5':
                    
                        uu, vv = ds['u10'].squeeze(), ds['v10'].squeeze()
                    
                    elif self.source_dataset == 'MAR':
                        
                        uu, vv = ds['UVz'].isel({'u_v':int(0)}).squeeze(),  ds['UVz'].isel({'u_v':int(1)}).squeeze()
                    
                    if self.agregate_daily:
                        uu = uu.resample(time='D').mean(dim='time')
                        vv = vv.resample(time='D').mean(dim='time')
                    
                    dir = self.calc_wind_dir(uu, vv)

                    # #------------->Stat<-------------
                    # dir_mean = self.calc_wind_dir(uu_mean, vv_mean)
                    
                    # diff=dir-dir_mean
                    
                    # mask = np.array(diff > 180)
                    # if np.any(mask):
                    #     diff[mask] -= 360
                                        
                    # dir_std = np.sqrt(np.nanmean((diff)**2))
                    # print(dir_std)
                    # # dir_std = self.yamartino_std(dir, dir_mean)
                    # #<------------------------------>
                    
                    ds['wind_dir'] = dir
                    data = ds['wind_dir']
                    
                    message=f"var {var_num}, calculate wind_dir_10m in degrees"
                    self.print_coord_data_and_name('wind_dir_10m',message,idx,jdx,uu)
                    
                    # if self.agregate_daily:
                    #     data = data.resample(time='D').mean(dim='time')
                    data = data.dropna(dim='time') # Drop NaN because time was not resample, so it means that data is put daily but hourly is keepen and must be filled by NaN, so drop it !
                    time = np.array(data['time'])
                                                
                    # data_diff = data - dir_mean
                    # mask = np.array(data_diff > 180)
                    # if np.any(mask):
                    #     data_diff[mask] -= 360

                    new_row = pd.DataFrame({
                        'Variable': [f'wind_dir_10m in degrees'],
                        'name': ['wind_dir_10m'],
                        'data_norm': [(np.array(data)-np.nanmin(np.array(data)))/(np.nanmax(np.array(data))-np.nanmin(np.array(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        # 'data_norm_centree': [np.array(data_diff/dir_std)],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'Z' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['z'].squeeze()
                        var_name = 'z'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['ZZp'].squeeze()
                        var_name = 'ZZp'

                    message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                    self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                    if self.agregate_daily:
                        data = data.resample(time='D').mean(dim='time')
                
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])

                    new_row = pd.DataFrame({
                        'Variable': [f'{data.long_name} in {data.units}'],
                        'name': [var_name],
                        'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'Q' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['q'].squeeze()
                        var_name = 'q'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['QQz'].squeeze()
                        var_name = 'QQz'
                        
                    message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                    self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                    if self.agregate_daily:
                        data = data.resample(time='D').mean(dim='time')
                
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])

                    new_row = pd.DataFrame({
                        'Variable': [f'{data.long_name} in {data.units}'],
                        'name': [var_name],
                        'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'RH' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['r'].squeeze()
                        var_name = 'r'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['RH'].squeeze()
                        var_name = 'RH'
                        
                    message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                    self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                    if self.agregate_daily:
                        data = data.resample(time='D').mean(dim='time')
                
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])

                    new_row = pd.DataFrame({
                        'Variable': [f'{data.long_name} in {data.units}'],
                        'name': [var_name],
                        'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                    
                if 'SSR' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['ssr'].squeeze()
                        var_name = 'ssr'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['SWnet'].squeeze()
                        var_name = 'SWnet'

                    message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                    self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                    if self.agregate_daily:
                        data = data.resample(time='D').mean(dim='time')
                
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])

                    new_row = pd.DataFrame({
                        'Variable': [f'{data.long_name} in {data.units}'],
                        'name': [var_name],
                        'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'SP' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['sp'].squeeze()
                        var_name = 'sp'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['SP'].squeeze()
                        var_name = 'SP'

                    message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                    self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                    if self.agregate_daily:
                        data = data.resample(time='D').mean(dim='time')
                
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])

                    new_row = pd.DataFrame({
                        'Variable': [f'{data.long_name} in {data.units}'],
                        'name': [var_name],
                        'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'PR_max' in self.list_var:
                    # if self.option == 'remove_tp' and 'precipitation' in str(data.attrs['long_name']):

                    #     continue
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['tp'].squeeze()
                        var_name = 'pr_max'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['MBrr_max'].squeeze()
                        var_name = 'MBrr_max' 
                                    
                    if self.calculate_daily_rain_max == True:
                        
                        pr_max = data.resample(time='D').max(dim='time')
                        
                        pr_max.attrs['long_name'] = 'Maximal total precipitations'
                        pr_max.attrs['units'] = 'm'
                                                    
                        message=f"var {var_num}, calculate Maximal total precipitations"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                        
                        # pr_max = pr_max.dropna(dim='time')
                        time = np.array(pr_max['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'{pr_max.long_name} in {pr_max.units}'],
                            'name': [var_name],
                            'data_norm': [np.array((pr_max-np.min(pr_max))/(np.nanmax(pr_max)-np.min(pr_max)))],
                            'data_norm_centree': [np.array((pr_max-np.nanmean(pr_max))/(np.nanstd(pr_max)))],
                            'data': [np.array(pr_max)],
                            'time': [time],
                        })
                        
                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                        
                    else:
                    
                        message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                        # data = data.dropna(dim='time')
                        time = np.array(data['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'{data.long_name} in {data.units}'],
                            'name': [var_name],
                            'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                            'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                            'data': [np.array(data)],
                            'time': [time],
                        })
                        
                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'PR_cum' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['tp'].squeeze()
                        var_name = 'pr_cum'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['MBrr'].squeeze()
                        var_name = 'MBrr' 
                        
                    if self.calculate_daily_rain_cumu:

                        pr_cu = data.resample(time="D").sum(dim='time')
                        pr_cu.attrs['long_name'] = 'Daily cumulative total precipitations'
                        pr_cu.attrs['units'] = 'm'
                        
                        message=f"var {var_num}, calculate cumulative total precipitations"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                        
                        # pr_cu = pr_cu.dropna(dim='time')
                        time = np.array(pr_cu['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'{pr_cu.long_name} in {pr_cu.units}'],
                            'name': [var_name],
                            'data_norm': [np.array((pr_cu-np.min(pr_cu))/(np.nanmax(pr_cu)-np.min(pr_cu)))],
                            'data_norm_centree': [np.array((pr_cu-np.nanmean(pr_cu))/(np.nanstd(pr_cu)))],
                            'data': [np.array(pr_cu)],
                            'time': [time],
                        })
                        
                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                    
                    else:
                        
                        message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                        # data = data.dropna(dim='time')
                        time = np.array(data['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'{data.long_name} in {data.units}'],
                            'name': [var_name],
                            'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                            'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                            'data': [np.array(data)],
                            'time': [time],
                        })
                        
                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'TCC' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['tcc'].squeeze()
                        var_name = 'tcc'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['CC'].squeeze()
                        var_name = 'CC'

                    message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                    self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                    if self.agregate_daily:
                        data = data.resample(time='D').mean(dim='time')
                
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])

                    new_row = pd.DataFrame({
                        'Variable': [f'{data.long_name} in {data.units}'],
                        'name': [var_name],
                        'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)      

                if 'wind_speed_700hPa' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1
    
                    if self.source_dataset == 'ERA5':
                    
                        uu, vv = ds['u'].squeeze(), ds['v'].squeeze()
                    
                    elif self.source_dataset == 'MAR':
                        
                        uu, vv = ds['UVp'].isel({'u_v':int(0)}).squeeze(),  ds['UVp'].isel({'u_v':int(1)}).squeeze()
                        
                    if self.agregate_daily:
                        uu = uu.resample(time='D').mean(dim='time')
                        vv = vv.resample(time='D').mean(dim='time')
                                                
                    #...............Wind speed................
                    
                    speed = np.sqrt(uu**2 + vv**2)

                    # #------------->Stat<-------------
                    # uu_mean, vv_mean = np.nanmean(uu), np.nanmean(vv)
                    # speed_mean = np.sqrt(uu_mean**2 + vv_mean**2)
                    # speed_std = np.sqrt(np.nanmean((speed - speed_mean)**2))
                    # #<------------------------------>
                    
                    ds['wind_speed'] = speed
                    data = ds['wind_speed']

                    message=f"var {var_num}, calculate wind_speed in m/s at 700hPa"
                    self.print_coord_data_and_name('wind_speed',message,idx,jdx,uu)
                    
                    data = data.dropna(dim='time') # Drop NaN because time was not resample, so it means that data is put daily but hourly is keepen and must be filled by NaN, so drop it !
                    time = np.array(data['time'])  

                    new_row = pd.DataFrame({
                        'Variable': ['wind_speed in m/s'],
                        'name': ['wind_speed'],
                        'data_norm': [np.array((data-np.nanmin(data))/(np.nanmax(data)-np.nanmin(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        # 'data_norm_centree': [np.array((data-speed_mean)/(speed_std))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'wind_dir_700hPa' in self.list_var:
                                
                    var_num = len(self.data_all['Variable'])+1
                                    
                    if self.source_dataset == 'ERA5':
                    
                        uu, vv = ds['u'].squeeze(), ds['v'].squeeze()
                    
                    elif self.source_dataset == 'MAR':
                        
                        uu, vv = ds['UVp'].isel({'u_v':int(0)}).squeeze(),  ds['UVp'].isel({'u_v':int(1)}).squeeze()
                    
                    if self.agregate_daily:
                        uu = uu.resample(time='D').mean(dim='time')
                        vv = vv.resample(time='D').mean(dim='time')
                    
                    dir = self.calc_wind_dir(uu, vv)

                    # #------------->Stat<-------------
                    # dir_mean = self.calc_wind_dir(uu_mean, vv_mean)
                    
                    # diff=dir-dir_mean
                    
                    # mask = np.array(diff > 180)
                    # if np.any(mask):
                    #     diff[mask] -= 360
                                        
                    # dir_std = np.sqrt(np.nanmean((diff)**2))
                    # print(dir_std)
                    # # dir_std = self.yamartino_std(dir, dir_mean)
                    # #<------------------------------>
                    
                    ds['wind_dir'] = dir
                    data = ds['wind_dir']
                    
                    message=f"var {var_num}, calculate wind_dir in degrees at 700hPa"
                    self.print_coord_data_and_name('wind_dir',message,idx,jdx,uu)
                    
                    # if self.agregate_daily:
                    #     data = data.resample(time='D').mean(dim='time')
                    data = data.dropna(dim='time') # Drop NaN because time was not resample, so it means that data is put daily but hourly is keepen and must be filled by NaN, so drop it !
                    time = np.array(data['time'])
                                                
                    # data_diff = data - dir_mean
                    # mask = np.array(data_diff > 180)
                    # if np.any(mask):
                    #     data_diff[mask] -= 360

                    new_row = pd.DataFrame({
                        'Variable': [f'wind_dir in degrees'],
                        'name': ['wind_dir'],
                        'data_norm': [(np.array(data)-np.nanmin(np.array(data)))/(np.nanmax(np.array(data))-np.nanmin(np.array(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        # 'data_norm_centree': [np.array(data_diff/dir_std)],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)    
                
                if 'dt' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        sp = ds['sp'].squeeze()
                        raw_t2 = ds['t2m'].squeeze()
                        if 'cad' in self.site.lower():
                            print(f"{TextColor.YELLOW}{TextColor.BOLD}Warning{TextColor.RESET} : For Cadarache, t2m (hourly) is filter and temperature is taken above 250 K !")
                            t2 = raw_t2.where(raw_t2 >= 250, other=np.nan) # A REVOIR
                            print('date filter < 250 K :', raw_t2['time'][np.where(raw_t2 < 250)].values)
                        else:
                            t2 = raw_t2
                        t = ds['t'].squeeze()
                        var_name = 'dt'
                        
                    elif self.source_dataset == 'MAR':
                        
                        sp = ds['SP'].squeeze()
                        t2 = ds['TTz'].squeeze()
                        t = ds['TTp'].squeeze()
                        var_name = 'dt'

                    # P0 = 1013.25 #hPa
                    if np.nanmin(sp.values) > 1000:  # Si toutes les valeurs de `sp` sont en Pa
                        sp = sp / 100

                    # P0 = 1013.25 #hPa
                    P0 = sp
                    P = self.calculation_gradient_pressure_level_used
                    h = (P-P0)*100/(1.225*9.80)# m
                    dt = (t2 - t)/(h*0.001)
                    ds[var_name] = dt
                    
                    data_dt = ds[var_name]
                    message = f"var {var_num}, calculate Temperature gradient in K/km"
                    self.print_coord_data_and_name(var_name,message,idx,jdx,t)
                    
                    if self.agregate_daily:
                        data_dt = data_dt.resample(time='D').mean(dim='time')
                        
                    # data_dt = data_dt.dropna(dim='time')
                    time = np.array(data_dt['time'])

                    new_row = pd.DataFrame({
                        'Variable': ['Temperature gradient in K/km'],
                        'name': [var_name],
                        'data_norm': [np.array((data_dt-np.nanmin(data_dt))/(np.nanmax(data_dt)-np.nanmin(data_dt)))],
                        'data_norm_centree': [np.array((data_dt-np.nanmean(data_dt))/(np.nanstd(data_dt)))],
                        'data': [np.array(data_dt)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 't2_max' in self.list_var:
                            
                    var_num = len(self.data_all['Variable'])+1
                    
                    
                    if self.source_dataset == 'ERA5':
                    
                        raw_data_tX = ds['t2m'].squeeze()
                        if 'cad' in self.site.lower():
                            print(f"{TextColor.YELLOW}{TextColor.BOLD}Warning{TextColor.RESET} : For Cadarache, t2m (hourly) is filter and temperature is taken above 250 K !")
                            data_tX = raw_data_tX.where(raw_data_tX >= 250, other=np.nan) # A REVOIR
                            print('date filter < 250 K :', raw_data_tX['time'][np.where(raw_data_tX < 250)].values)
                        else:
                            data_tX = raw_data_tX
                            
                        var_name = 't2m_max'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data_tX = ds['TTmax'].squeeze()
                        var_name = 'TTmax'
                    
                    if self.calculate_daily_tmax_min:
                        
                        message = f"var {var_num}, calculate Maximal 2m temperature"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data_tX)
                        
                        data_tX = data_tX.resample(time='D').max(dim='time')
                        
                        # data_tX = data_tX.dropna(dim='time') #drop nan if there is !
                        time = np.array(data_tX['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'Maximal 2m temperature'],
                            'name': [var_name],
                            'data_norm': [np.array((data_tX-np.min(data_tX))/(np.nanmax(data_tX)-np.min(data_tX)))],
                            'data_norm_centree': [np.array((data_tX-np.mean(data_tX))/(np.std(data_tX)))],
                            'data': [np.array(data_tX)],
                            'time': [time],
                        })

                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                    
                    else:
                        message=f"var {var_num}, getting {str(data_tX.attrs['long_name'])}"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data_tX)
                    
                        # data_tX = data_tX.dropna(dim='time')
                        time = np.array(data_tX['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'{data_tX.long_name} in {data_tX.units}'],
                            'name': [var_name],
                            'data_norm': [np.array((data_tX-np.min(data_tX))/(np.nanmax(data_tX)-np.min(data_tX)))],
                            'data_norm_centree': [np.array((data_tX-np.nanmean(data_tX))/(np.nanstd(data_tX)))],
                            'data': [np.array(data_tX)],
                            'time': [time],
                        })
                        
                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)   
                    
                if 't2_min' in self.list_var:
                            
                    var_num = len(self.data_all['Variable'])+1
                    
                    
                    if self.source_dataset == 'ERA5':
                    
                        raw_data_tN = ds['t2m'].squeeze()
                        if 'cad' in self.site.lower():
                            print(f"{TextColor.YELLOW}{TextColor.BOLD}Warning{TextColor.RESET} : For Cadarache, t2m (hourly) is filter and temperature is taken above 250 K !")
                            data_tN = raw_data_tN.where(raw_data_tN >= 250, other=np.nan) # A REVOIR
                            print('date filter < 250 K :', raw_data_tN['time'][np.where(raw_data_tN < 250)].values)
                        else:
                            data_tN = raw_data_tN
                            
                        var_name = 't2m_min'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data_tN = ds['TTmin'].squeeze()
                        var_name = 'TTmin'
                    
                    if self.calculate_daily_tmax_min:
                        
                        message = f"var {var_num}, calculate Minimal 2m temperature"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data_tN)
                        
                        data_tN = data_tN.resample(time='D').min(dim='time')
                        
                        # data_tN = data_tN.dropna(dim='time') #drop nan if there is !
                        time = np.array(data_tN['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'Minimal 2m temperature'],
                            'name': [var_name],
                            'data_norm': [np.array((data_tN-np.min(data_tN))/(np.nanmax(data_tN)-np.min(data_tN)))],
                            'data_norm_centree': [np.array((data_tN-np.mean(data_tN))/(np.std(data_tN)))],
                            'data': [np.array(data_tN)],
                            'time': [time],
                        })

                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                    
                    else:
                        message=f"var {var_num}, getting {str(data_tN.attrs['long_name'])}"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data_tN)
                    
                        # data_tN = data_tN.dropna(dim='time')
                        time = np.array(data_tN['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'{data_tN.long_name} in {data_tN.units}'],
                            'name': [var_name],
                            'data_norm': [np.array((data_tN-np.min(data_tN))/(np.nanmax(data_tN)-np.min(data_tN)))],
                            'data_norm_centree': [np.array((data_tN-np.nanmean(data_tN))/(np.nanstd(data_tN)))],
                            'data': [np.array(data_tN)],
                            'time': [time],
                        })
                        
                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)   
            
             
            if 'gre' in self.site.lower():
                
                if 'TCC' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['tcc'].squeeze()
                        var_name = 'tcc'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['CC'].squeeze()
                        var_name = 'CC'
                    print(data)
                    message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                    self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                    if self.agregate_daily:
                        data = data.resample(time='D').mean(dim='time')
                
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])

                    new_row = pd.DataFrame({
                        'Variable': [f'{data.long_name} in {data.units}'],
                        'name': [var_name],
                        'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'PR_max' in self.list_var:
                    # if self.option == 'remove_tp' and 'precipitation' in str(data.attrs['long_name']):

                    #     continue
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['tp'].squeeze()
                        var_name = 'pr_max'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['MBrr_max'].squeeze()
                        var_name = 'MBrr_max' 
                                    
                    if self.calculate_daily_rain_max == True:
                        
                        pr_max = data.resample(time='D').max(dim='time')
                        
                        pr_max.attrs['long_name'] = 'Maximal total precipitations'
                        pr_max.attrs['units'] = 'm'
                                                    
                        message=f"var {var_num}, calculate Maximal total precipitations"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                        
                        # pr_max = pr_max.dropna(dim='time')
                        time = np.array(pr_max['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'{pr_max.long_name} in {pr_max.units}'],
                            'name': [var_name],
                            'data_norm': [np.array((pr_max-np.min(pr_max))/(np.nanmax(pr_max)-np.min(pr_max)))],
                            'data_norm_centree': [np.array((pr_max-np.nanmean(pr_max))/(np.nanstd(pr_max)))],
                            'data': [np.array(pr_max)],
                            'time': [time],
                        })
                        
                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                        
                    else:
                    
                        message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                        # data = data.dropna(dim='time')
                        time = np.array(data['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'{data.long_name} in {data.units}'],
                            'name': [var_name],
                            'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                            'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                            'data': [np.array(data)],
                            'time': [time],
                        })
                        
                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'PR_cum' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['tp'].squeeze()
                        var_name = 'pr_cum'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['MBrr'].squeeze()
                        var_name = 'MBrr' 
                        
                    if self.calculate_daily_rain_cumu:

                        pr_cu = data.resample(time="D").sum(dim='time')
                        pr_cu.attrs['long_name'] = 'Daily cumulative total precipitations'
                        pr_cu.attrs['units'] = 'm'
                        
                        message=f"var {var_num}, calculate cumulative total precipitations"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                        
                        # pr_cu = pr_cu.dropna(dim='time')
                        time = np.array(pr_cu['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'{pr_cu.long_name} in {pr_cu.units}'],
                            'name': [var_name],
                            'data_norm': [np.array((pr_cu-np.min(pr_cu))/(np.nanmax(pr_cu)-np.min(pr_cu)))],
                            'data_norm_centree': [np.array((pr_cu-np.nanmean(pr_cu))/(np.nanstd(pr_cu)))],
                            'data': [np.array(pr_cu)],
                            'time': [time],
                        })
                        
                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                    
                    else:
                        
                        message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                        # data = data.dropna(dim='time')
                        time = np.array(data['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'{data.long_name} in {data.units}'],
                            'name': [var_name],
                            'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                            'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                            'data': [np.array(data)],
                            'time': [time],
                        })
                        
                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)      
                
                if 'Q' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['q'].squeeze()
                        var_name = 'q'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['QQz'].squeeze()
                        var_name = 'QQz'
                        
                    message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                    self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                    if self.agregate_daily:
                        data = data.resample(time='D').mean(dim='time')
                
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])

                    new_row = pd.DataFrame({
                        'Variable': [f'{data.long_name} in {data.units}'],
                        'name': [var_name],
                        'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'RH' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['r'].squeeze()
                        var_name = 'r'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['RH'].squeeze()
                        var_name = 'RH'
                        
                    message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                    self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                    if self.agregate_daily:
                        data = data.resample(time='D').mean(dim='time')
                
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])

                    new_row = pd.DataFrame({
                        'Variable': [f'{data.long_name} in {data.units}'],
                        'name': [var_name],
                        'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'SP' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['sp'].squeeze()
                        var_name = 'sp'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['SP'].squeeze()
                        var_name = 'SP'

                    message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                    self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                    if self.agregate_daily:
                        data = data.resample(time='D').mean(dim='time')
                
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])

                    new_row = pd.DataFrame({
                        'Variable': [f'{data.long_name} in {data.units}'],
                        'name': [var_name],
                        'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'SSR' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['ssr'].squeeze()
                        var_name = 'ssr'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['SWnet'].squeeze()
                        var_name = 'SWnet'

                    message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                    self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                    if self.agregate_daily:
                        data = data.resample(time='D').mean(dim='time')
                
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])

                    new_row = pd.DataFrame({
                        'Variable': [f'{data.long_name} in {data.units}'],
                        'name': [var_name],
                        'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True) 
                
                if 't2_max' in self.list_var:
                            
                    var_num = len(self.data_all['Variable'])+1
                    
                    
                    if self.source_dataset == 'ERA5':
                    
                        raw_data_tX = ds['t2m'].squeeze()
                        if 'cad' in self.site.lower():
                            print(f"{TextColor.YELLOW}{TextColor.BOLD}Warning{TextColor.RESET} : For Cadarache, t2m (hourly) is filter and temperature is taken above 250 K !")
                            data_tX = raw_data_tX.where(raw_data_tX >= 250, other=np.nan) # A REVOIR
                            print('date filter < 250 K :', raw_data_tX['time'][np.where(raw_data_tX < 250)].values)
                        else:
                            data_tX = raw_data_tX
                            
                        var_name = 't2m_max'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data_tX = ds['TTmax'].squeeze()
                        var_name = 'TTmax'
                    
                    if self.calculate_daily_tmax_min:
                        
                        message = f"var {var_num}, calculate Maximal 2m temperature"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data_tX)
                        
                        data_tX = data_tX.resample(time='D').max(dim='time')
                        
                        # data_tX = data_tX.dropna(dim='time') #drop nan if there is !
                        time = np.array(data_tX['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'Maximal 2m temperature'],
                            'name': [var_name],
                            'data_norm': [np.array((data_tX-np.min(data_tX))/(np.nanmax(data_tX)-np.min(data_tX)))],
                            'data_norm_centree': [np.array((data_tX-np.mean(data_tX))/(np.std(data_tX)))],
                            'data': [np.array(data_tX)],
                            'time': [time],
                        })

                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                    
                    else:
                        message=f"var {var_num}, getting {str(data_tX.attrs['long_name'])}"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data_tX)
                    
                        # data_tX = data_tX.dropna(dim='time')
                        time = np.array(data_tX['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'{data_tX.long_name} in {data_tX.units}'],
                            'name': [var_name],
                            'data_norm': [np.array((data_tX-np.min(data_tX))/(np.nanmax(data_tX)-np.min(data_tX)))],
                            'data_norm_centree': [np.array((data_tX-np.nanmean(data_tX))/(np.nanstd(data_tX)))],
                            'data': [np.array(data_tX)],
                            'time': [time],
                        })
                        
                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)   
                    
                if 't2_min' in self.list_var:
                            
                    var_num = len(self.data_all['Variable'])+1
                    
                    
                    if self.source_dataset == 'ERA5':
                    
                        raw_data_tN = ds['t2m'].squeeze()
                        if 'cad' in self.site.lower():
                            print(f"{TextColor.YELLOW}{TextColor.BOLD}Warning{TextColor.RESET} : For Cadarache, t2m (hourly) is filter and temperature is taken above 250 K !")
                            data_tN = raw_data_tN.where(raw_data_tN >= 250, other=np.nan) # A REVOIR
                            print('date filter < 250 K :', raw_data_tN['time'][np.where(raw_data_tN < 250)].values)
                        else:
                            data_tN = raw_data_tN
                            
                        var_name = 't2m_min'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data_tN = ds['TTmin'].squeeze()
                        var_name = 'TTmin'
                    
                    if self.calculate_daily_tmax_min:
                        
                        message = f"var {var_num}, calculate Minimal 2m temperature"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data_tN)
                        
                        data_tN = data_tN.resample(time='D').min(dim='time')
                        
                        # data_tN = data_tN.dropna(dim='time') #drop nan if there is !
                        time = np.array(data_tN['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'Minimal 2m temperature'],
                            'name': [var_name],
                            'data_norm': [np.array((data_tN-np.min(data_tN))/(np.nanmax(data_tN)-np.min(data_tN)))],
                            'data_norm_centree': [np.array((data_tN-np.mean(data_tN))/(np.std(data_tN)))],
                            'data': [np.array(data_tN)],
                            'time': [time],
                        })

                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                    
                    else:
                        message=f"var {var_num}, getting {str(data_tN.attrs['long_name'])}"
                        self.print_coord_data_and_name(var_name,message,idx,jdx,data_tN)
                    
                        # data_tN = data_tN.dropna(dim='time')
                        time = np.array(data_tN['time'])

                        new_row = pd.DataFrame({
                            'Variable': [f'{data_tN.long_name} in {data_tN.units}'],
                            'name': [var_name],
                            'data_norm': [np.array((data_tN-np.min(data_tN))/(np.nanmax(data_tN)-np.min(data_tN)))],
                            'data_norm_centree': [np.array((data_tN-np.nanmean(data_tN))/(np.nanstd(data_tN)))],
                            'data': [np.array(data_tN)],
                            'time': [time],
                        })
                        
                        self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)   
                
                if 'dt' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        sp = ds['sp'].squeeze()
                        raw_t2 = ds['t2m'].squeeze()
                        if 'cad' in self.site.lower():
                            print(f"{TextColor.YELLOW}{TextColor.BOLD}Warning{TextColor.RESET} : For Cadarache, t2m (hourly) is filter and temperature is taken above 250 K !")
                            t2 = raw_t2.where(raw_t2 >= 250, other=np.nan) # A REVOIR
                            print('date filter < 250 K :', raw_t2['time'][np.where(raw_t2 < 250)].values)
                        else:
                            t2 = raw_t2
                        t = ds['t'].squeeze()
                        var_name = 'dt'
                        
                    elif self.source_dataset == 'MAR':
                        
                        sp = ds['SP'].squeeze()
                        t2 = ds['TTz'].squeeze()
                        t = ds['TTp'].squeeze()
                        var_name = 'dt'

                    # P0 = 1013.25 #hPa
                    if np.nanmin(sp.values) > 1000:  # Si toutes les valeurs de `sp` sont en Pa
                        sp = sp / 100

                    # P0 = 1013.25 #hPa
                    P0 = sp
                    P = self.calculation_gradient_pressure_level_used
                    h = (P-P0)*100/(1.225*9.80)# m
                    dt = (t2 - t)/(h*0.001)
                    ds[var_name] = dt
                    
                    data_dt = ds[var_name]
                    message = f"var {var_num}, calculate Temperature gradient in K/km"
                    self.print_coord_data_and_name(var_name,message,idx,jdx,t)
                    
                    if self.agregate_daily:
                        data_dt = data_dt.resample(time='D').mean(dim='time')
                        
                    # data_dt = data_dt.dropna(dim='time')
                    time = np.array(data_dt['time'])

                    new_row = pd.DataFrame({
                        'Variable': ['Temperature gradient in K/km'],
                        'name': [var_name],
                        'data_norm': [np.array((data_dt-np.nanmin(data_dt))/(np.nanmax(data_dt)-np.nanmin(data_dt)))],
                        'data_norm_centree': [np.array((data_dt-np.nanmean(data_dt))/(np.nanstd(data_dt)))],
                        'data': [np.array(data_dt)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'wind_speed_700hPa' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1
    
                    if self.source_dataset == 'ERA5':
                    
                        uu, vv = ds['u'].squeeze(), ds['v'].squeeze()
                    
                    elif self.source_dataset == 'MAR':
                        
                        uu, vv = ds['UVp'].isel({'u_v':int(0)}).squeeze(),  ds['UVp'].isel({'u_v':int(1)}).squeeze()
                        
                    if self.agregate_daily:
                        uu = uu.resample(time='D').mean(dim='time')
                        vv = vv.resample(time='D').mean(dim='time')
                                                
                    #...............Wind speed................
                    
                    speed = np.sqrt(uu**2 + vv**2)

                    # #------------->Stat<-------------
                    # uu_mean, vv_mean = np.nanmean(uu), np.nanmean(vv)
                    # speed_mean = np.sqrt(uu_mean**2 + vv_mean**2)
                    # speed_std = np.sqrt(np.nanmean((speed - speed_mean)**2))
                    # #<------------------------------>
                    
                    ds['wind_speed'] = speed
                    data = ds['wind_speed']

                    message=f"var {var_num}, calculate wind_speed in m/s at 700hPa"
                    self.print_coord_data_and_name('wind_speed',message,idx,jdx,uu)
                    
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])  

                    new_row = pd.DataFrame({
                        'Variable': ['wind_speed in m/s'],
                        'name': ['wind_speed'],
                        'data_norm': [np.array((data-np.nanmin(data))/(np.nanmax(data)-np.nanmin(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        # 'data_norm_centree': [np.array((data-speed_mean)/(speed_std))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'wind_dir_700hPa' in self.list_var:
                                
                    var_num = len(self.data_all['Variable'])+1
                                    
                    if self.source_dataset == 'ERA5':
                    
                        uu, vv = ds['u'].squeeze(), ds['v'].squeeze()
                    
                    elif self.source_dataset == 'MAR':
                        
                        uu, vv = ds['UVp'].isel({'u_v':int(0)}).squeeze(),  ds['UVp'].isel({'u_v':int(1)}).squeeze()
                    
                    if self.agregate_daily:
                        uu = uu.resample(time='D').mean(dim='time')
                        vv = vv.resample(time='D').mean(dim='time')
                    
                    dir = self.calc_wind_dir(uu, vv)

                    # #------------->Stat<-------------
                    # dir_mean = self.calc_wind_dir(uu_mean, vv_mean)
                    
                    # diff=dir-dir_mean
                    
                    # mask = np.array(diff > 180)
                    # if np.any(mask):
                    #     diff[mask] -= 360
                                        
                    # dir_std = np.sqrt(np.nanmean((diff)**2))
                    # print(dir_std)
                    # # dir_std = self.yamartino_std(dir, dir_mean)
                    # #<------------------------------>
                    
                    ds['wind_dir'] = dir
                    data = ds['wind_dir']
                    
                    message=f"var {var_num}, calculate wind_dir in degrees at 700hPa"
                    self.print_coord_data_and_name('wind_dir',message,idx,jdx,uu)
                    
                    # if self.agregate_daily:
                    #     data = data.resample(time='D').mean(dim='time')
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])
                                                
                    # data_diff = data - dir_mean
                    # mask = np.array(data_diff > 180)
                    # if np.any(mask):
                    #     data_diff[mask] -= 360

                    new_row = pd.DataFrame({
                        'Variable': [f'wind_dir in degrees'],
                        'name': ['wind_dir'],
                        'data_norm': [(np.array(data)-np.nanmin(np.array(data)))/(np.nanmax(np.array(data))-np.nanmin(np.array(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        # 'data_norm_centree': [np.array(data_diff/dir_std)],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)   
                
                if 'wind_speed_10m' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1
    
                    if self.source_dataset == 'ERA5':
                    
                        uu, vv = ds['u10'].squeeze(), ds['v10'].squeeze()
                    
                    elif self.source_dataset == 'MAR':
                        
                        uu, vv = ds['UVz'].isel({'u_v':int(0)}).squeeze(),  ds['UVz'].isel({'u_v':int(1)}).squeeze()
                        
                    if self.agregate_daily:
                        uu = uu.resample(time='D').mean(dim='time')
                        vv = vv.resample(time='D').mean(dim='time')
                                                
                    #...............Wind speed................
                    
                    speed = np.sqrt(uu**2 + vv**2)

                    # #------------->Stat<-------------
                    # uu_mean, vv_mean = np.nanmean(uu), np.nanmean(vv)
                    # speed_mean = np.sqrt(uu_mean**2 + vv_mean**2)
                    # speed_std = np.sqrt(np.nanmean((speed - speed_mean)**2))
                    # #<------------------------------>
                    
                    ds['wind_speed_10m'] = speed
                    data = ds['wind_speed_10m']

                    message=f"var {var_num}, calculate wind_speed_10m in m/s"
                    self.print_coord_data_and_name('wind_speed_10m',message,idx,jdx,uu)
                    
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])  

                    new_row = pd.DataFrame({
                        'Variable': ['wind_speed_10m in m/s'],
                        'name': ['wind_speed_10m'],
                        'data_norm': [np.array((data-np.nanmin(data))/(np.nanmax(data)-np.nanmin(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        # 'data_norm_centree': [np.array((data-speed_mean)/(speed_std))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'wind_dir_10m' in self.list_var:
                                
                    var_num = len(self.data_all['Variable'])+1
                                    
                    if self.source_dataset == 'ERA5':
                    
                        uu, vv = ds['u10'].squeeze(), ds['v10'].squeeze()
                    
                    elif self.source_dataset == 'MAR':
                        
                        uu, vv = ds['UVz'].isel({'u_v':int(0)}).squeeze(),  ds['UVz'].isel({'u_v':int(1)}).squeeze()
                    
                    if self.agregate_daily:
                        uu = uu.resample(time='D').mean(dim='time')
                        vv = vv.resample(time='D').mean(dim='time')
                    
                    dir = self.calc_wind_dir(uu, vv)

                    # #------------->Stat<-------------
                    # dir_mean = self.calc_wind_dir(uu_mean, vv_mean)
                    
                    # diff=dir-dir_mean
                    
                    # mask = np.array(diff > 180)
                    # if np.any(mask):
                    #     diff[mask] -= 360
                                        
                    # dir_std = np.sqrt(np.nanmean((diff)**2))
                    # print(dir_std)
                    # # dir_std = self.yamartino_std(dir, dir_mean)
                    # #<------------------------------>
                    
                    ds['wind_dir'] = dir
                    data = ds['wind_dir']
                    
                    message=f"var {var_num}, calculate wind_dir_10m in degrees"
                    self.print_coord_data_and_name('wind_dir_10m',message,idx,jdx,uu)
                    
                    # if self.agregate_daily:
                    #     data = data.resample(time='D').mean(dim='time')
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])
                                                
                    # data_diff = data - dir_mean
                    # mask = np.array(data_diff > 180)
                    # if np.any(mask):
                    #     data_diff[mask] -= 360

                    new_row = pd.DataFrame({
                        'Variable': [f'wind_dir_10m in degrees'],
                        'name': ['wind_dir_10m'],
                        'data_norm': [(np.array(data)-np.nanmin(np.array(data)))/(np.nanmax(np.array(data))-np.nanmin(np.array(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        # 'data_norm_centree': [np.array(data_diff/dir_std)],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                
                if 'Z' in self.list_var:
                    
                    var_num = len(self.data_all['Variable'])+1

                    if self.source_dataset == 'ERA5':
                    
                        data = ds['z'].squeeze()
                        var_name = 'z'
                        
                    elif self.source_dataset == 'MAR':
                        
                        data = ds['ZZp'].squeeze()
                        var_name = 'ZZp'

                    message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                    self.print_coord_data_and_name(var_name,message,idx,jdx,data)
                    
                    if self.agregate_daily:
                        data = data.resample(time='D').mean(dim='time')
                
                    # data = data.dropna(dim='time')
                    time = np.array(data['time'])

                    new_row = pd.DataFrame({
                        'Variable': [f'{data.long_name} in {data.units}'],
                        'name': [var_name],
                        'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                        'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                        'data': [np.array(data)],
                        'time': [time],
                    })
                    
                    self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
            
        
        ds.close()
        data, speed, dir = None, None, None
        for i in range(len(self.data_all['name'])):
            size_time = len(self.data_all['time'][i])
            size_data = len(self.data_all['data'][i])
            size_data_norm = len(self.data_all['data_norm'][i])
            size_data_norm_centree = len(self.data_all['data_norm_centree'][i])

            # Check for size mismatches
            if not (size_time == size_data == size_data_norm == size_data_norm_centree):
                raise ValueError(f"Size mismatch at index {i}: "
                                f"time={size_time}, data={size_data}, "
                                f"data_norm={size_data_norm}, data_norm_centree={size_data_norm_centree}")

        return self.data_all