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

    def __init__(self, input_path, site, lon, lat, period, agregate_daily, calculate_daily_tmax_min, calculate_daily_rain_max, calculate_daily_rain_cumu, calculation_gradient_pressure_level_used,
                 filter_event_from_pr_file=False, event_from_pr_file=None):
        
        self.input_path = input_path
        self.site = site
        self.lon = lon
        self.lat = lat
        self.period = period
        self.calculate_daily_tmax_min = calculate_daily_tmax_min
        self.calculate_daily_rain_max = calculate_daily_rain_max
        self.calculate_daily_rain_cumu = calculate_daily_rain_cumu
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
            t = None
            t2 = None
            sp = None
            pr = 0
            var_num = 0
            
            #----------|First loop to open all listed file in directory|---------
            for file_name in files:

                uu = None
                vv = None
                
                file_path = os.path.join(directory, file_name)
                ds = xr.open_dataset(file_path) # Open netcdf file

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
                                
                #----------|Second loop for all variable open file|-----------
                for var_name, var in ds.variables.items():

                    if len(ds[var_name].dims) > 2:

                        var_num = len(self.data_all['Variable'])+1

                        if 'expver' in ds.variables and 'expver' in ds[var_name].dims:
                            data = ds[var_name].isel({lat_name: jdx, lon_name: idx, 'expver':int(0)})
                        else:
                            data = ds[var_name].isel({lat_name: jdx, lon_name: idx})
                        data= data.squeeze()
                        
                        if 'description' in data.attrs:
                            data.attrs['long_name'] = data.attrs['description']

                        #---------------|Search for specific var name|----------------#

                        if 'u' in var_name.lower(): 
                            
                            uu = data
                            
                            #-----Vérifie si u et v dans le même fichier----
                            for dims_name,dim in ds.sizes.items():

                                if 'u' in dims_name and 'v' in dims_name:
                                    uu, vv = uu.isel({dims_name:int(0)}),  uu.isel({dims_name:int(1)})

                            if '10' in var_name.lower() or 'z' in var_name.lower():
                                name_speed = 'wind_speed_10m'
                                name_dir = 'wind_dir_10m'
                            else:
                                name_speed = 'wind_speed'
                                name_dir = 'wind_dir'
                            
                            if vv is None:
                                continue
                                
                        if 'v' in var_name.lower() and vv is None:
                            vv = data
                            if '10' in var_name or 'z' in var_name.lower():
                                name_speed = 'wind_speed_10m'
                                name_dir = 'wind_dir_10m'
                            else:
                                name_speed = 'wind_speed'
                                name_dir = 'wind_dir'
                            if uu is None:
                                continue
                        
                        # if 't' == var_name or 'ttp' in var_name.lower():
                        #     t = data
                        #     if t2 is None:
                        #         continue

                        # if 't2' in var_name or 'tz' in var_name.lower():
                        #     # t2 = data
                        #     if 'cad' in self.site.lower():
                        #         print(f"{TextColor.YELLOW}{TextColor.BOLD}Warning{TextColor.RESET} : For Cadarache, t2m (hourly) is filter and temperature is taken above 250 K !")
                        #         t2 = data.where(data >= 250, other=np.nan) # A REVOIR
                        #         print('date filter < 250 K :', data['time'][np.where(data < 250)].values)
                        #     else:
                        #         t2 = data
                        #     if t is None:
                        #         continue
                                
                        # if 'sp' in var_name.lower():
                        #     sp = data
                        #     if np.nanmin(sp.values) > 1000:  # Si toutes les valeurs de `sp` sont en Pa
                        #         sp = sp / 100
                        
                        if 't' == var_name or 'ttp' in var_name.lower():

                            t = data
                            if t2 is None or sp is None:
                                continue

                        if 't2' in var_name or 'tz' in var_name.lower():
                            # t2 = data
                            if 'cad' in self.site.lower():
                                print(f"{TextColor.YELLOW}{TextColor.BOLD}Warning{TextColor.RESET} : For Cadarache, t2m (hourly) is filter and temperature is taken above 250 K !")
                                t2 = data.where(data >= 250, other=np.nan) # A REVOIR
                                print('date filter < 250 K :', data['time'][np.where(data < 250)].values)
                            else:
                                t2 = data
                            if t is None or sp is None:
                                continue

                        if 'sp' in var_name.lower():
                            sp = data

                            if t is None or t2 is None:
                                continue

                        
                        #------------------------------------------------------#

                        #---------------|Temperature treatment|----------------#

                        if t is not None and t2 is not None and sp is not None:
                            
                            #_________________get surface pressure_____________________

                            data = sp
                            message=f"var {var_num}, getting {str(data.attrs['long_name'])}"
                            self.print_coord_data_and_name('sp',message,idx,jdx,data)

                            if self.agregate_daily:

                                data = data.resample(time='D').mean(dim='time')

                            # data = data.dropna(dim='time')
                            time = np.array(data['time'])

                            new_row = pd.DataFrame({
                                'Variable': [f'{data.long_name} in {data.units}'],
                                'name': ['sp'],
                                'data_norm': [np.array((data-np.min(data))/(np.nanmax(data)-np.min(data)))],
                                'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                                'data': [np.array(data)],
                                'time': [time],
                            })

                            self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                            
                            #_________________get temperature gradient__________________

                            var_num = len(self.data_all['Variable'])+1

                            # P0 = 1013.25 #hPa
                            if np.nanmin(sp.values) > 1000:  # Si toutes les valeurs de `sp` sont en Pa
                                sp = sp / 100

                            # P0 = 1013.25 #hPa
                            P0 = sp
                            P = self.calculation_gradient_pressure_level_used
                            h = (P-P0)*100/(1.225*9.80)# m
                            dt = (t2 - t)/(h*0.001)
                            ds['dt'] = dt
                            
                            data_dt = ds['dt']
                            message = f"var {var_num}, calculate Temperature gradient in K/km"
                            self.print_coord_data_and_name('dt',message,idx,jdx,t)
                            
                            if self.agregate_daily:
                                data_dt = data_dt.resample(time='D').mean(dim='time')
                                
                            # data_dt = data_dt.dropna(dim='time')
                            time = np.array(data_dt['time'])

                            new_row = pd.DataFrame({
                                'Variable': ['Temperature gradient in K/km'],
                                'name': ['dt'],
                                'data_norm': [np.array((data_dt-np.nanmin(data_dt))/(np.nanmax(data_dt)-np.nanmin(data_dt)))],
                                'data_norm_centree': [np.array((data_dt-np.nanmean(data_dt))/(np.nanstd(data_dt)))],
                                'data': [np.array(data_dt)],
                                'time': [time],
                            })
                            
                            self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                            
                            #_______________________________________________________________

                            #_________________get daily Tmax and Tmin_______________________
                            
                            if self.calculate_daily_tmax_min == True:
                                
                                ds['t2m'] = t2

                                #...............Tmax...............
                                
                                var_num = len(self.data_all['Variable'])+1
                                
                                data_tX = ds['t2m']
                                
                                message = f"var {var_num}, calculate Maximal 2m temperature"
                                self.print_coord_data_and_name('t2m_max',message,idx,jdx,t2)
                                
                                if self.agregate_daily:
                                    data_tX = data_tX.resample(time='D').max(dim='time')
                                
                                # data_tX = data_tX.dropna(dim='time') #drop nan if there is !
                                time = np.array(data_tX['time'])

                                new_row = pd.DataFrame({
                                    'Variable': [f'Maximal 2m temperature'],
                                    'name': ['t2m_max'],
                                    'data_norm': [np.array((data_tX-np.min(data_tX))/(np.nanmax(data_tX)-np.min(data_tX)))],
                                    'data_norm_centree': [np.array((data_tX-np.mean(data_tX))/(np.std(data_tX)))],
                                    'data': [np.array(data_tX)],
                                    'time': [time],
                                })

                                self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                                
                                #...............Tmin................
                                
                                var_num = len(self.data_all['Variable'])+1

                                data_tN = ds['t2m']
                                                                
                                message = f"var {var_num}, calculate Minimal 2m temperature"
                                self.print_coord_data_and_name('t2m_min',message,idx,jdx,t2)
                                
                                if self.agregate_daily:
                                    data_tN = data_tN.resample(time='D').min(dim='time')
                                    
                                # data_tN = data_tN.dropna(dim='time') # drop nan if there is !
                                time = np.array(data_tN['time'])

                                new_row = pd.DataFrame({
                                    'Variable': [f'Minimal 2m temperature'],
                                    'name': ['t2m_min'],
                                    'data_norm': [np.array((data_tN-np.min(data_tN))/(np.nanmax(data_tN)-np.min(data_tN)))],
                                    'data_norm_centree': [np.array((data_tN-np.mean(data_tN))/(np.std(data_tN)))],
                                    'data': [np.array(data_tN)],
                                    'time': [time],
                                })

                                self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                            
                            #__________________________________________________________
                            
                            data = t2
                            t = None
                            t2 = None
                            sp = None
                            continue

                        #------------------------------------------------------#

                        #------------------|Wind treatment|--------------------#

                        if uu is not None and vv is not None:

                            ds['uu'] = uu
                            ds['vv'] = vv
                            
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

                            message=f"var {var_num}, calculate {name_speed} in m/s"
                            self.print_coord_data_and_name(f'{name_speed}',message,idx,jdx,uu)
                            
                            data = data.dropna(dim='time') # Drop NaN because time was not resample, so it means that data is put daily but hourly is keepen and must be filled by NaN, so drop it !
                            time = np.array(data['time'])  

                            new_row = pd.DataFrame({
                                'Variable': [f'{name_speed} in m/s'],
                                'name': [name_speed],
                                'data_norm': [np.array((data-np.nanmin(data))/(np.nanmax(data)-np.nanmin(data)))],
                                'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                                # 'data_norm_centree': [np.array((data-speed_mean)/(speed_std))],
                                'data': [np.array(data)],
                                'time': [time],
                            })

                            # sns.histplot(np.array((data-speed_mean)/(speed_std)), kde=True, color='blue',stat="probability", alpha=0.5, bins=40)
                            # # sns.histplot(np.array((data-np.nanmean(data))/(np.nanstd(data))), kde=True, color='blue',stat="probability", alpha=0.5, bins=40)

                            # plt.title(f"PDF - {name_speed}")
                            # plt.xlabel(f"{name_speed}")
                            # plt.ylabel("Density")
                            # plt.savefig(f'C:/Users/MV276930/Pictures/uv_{name_speed}.png')
                            # plt.close()
                            
                            self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)

                            #...............Wind direction................

                            var_num = len(self.data_all['Variable'])+1
                            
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
                            
                            message=f"var {var_num}, calculate {name_dir} in degrees"
                            self.print_coord_data_and_name(f'{name_dir}',message,idx,jdx,uu)
                            
                            # if self.agregate_daily:
                            #     data = data.resample(time='D').mean(dim='time')
                            data = data.dropna(dim='time') # Drop NaN because time was not resample, so it means that data is put daily but hourly is keepen and must be filled by NaN, so drop it !
                            time = np.array(data['time'])
                                                        
                            # data_diff = data - dir_mean
                            # mask = np.array(data_diff > 180)
                            # if np.any(mask):
                            #     data_diff[mask] -= 360

                            new_row = pd.DataFrame({
                                'Variable': [f'{name_dir} in degrees'],
                                'name': [name_dir],
                                'data_norm': [(np.array(data)-np.nanmin(np.array(data)))/(np.nanmax(np.array(data))-np.nanmin(np.array(data)))],
                                'data_norm_centree': [np.array((data-np.nanmean(data))/(np.nanstd(data)))],
                                # 'data_norm_centree': [np.array(data_diff/dir_std)],
                                'data': [np.array(data)],
                                'time': [time],
                            })
                            
                            # # Plot PDF for File 1
                            # sns.histplot(np.array(data_diff/dir_std), kde=True, color='blue',stat="probability", alpha=0.5, bins=40)
                            # sns.histplot(np.array((data-np.nanmean(data))/(np.nanstd(data))), kde=True, color='blue',stat="probability", alpha=0.5, bins=40)

                            # plt.title(f"PDF - {name_dir}")
                            # plt.xlabel(f"{name_dir}")
                            # plt.ylabel("Density")
                            # plt.savefig(f'C:/Users/MV276930/Pictures/Old_{name_dir}.png')
                            # plt.close()
                            
                            self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)

                            continue
                        
                        #------------------------------------------------------#

                        #-------------|precipitation treatment|----------------#
                        # if self.option == 'remove_tp' and 'precipitation' in str(data.attrs['long_name']):

                        #     continue

                        if 'precipitation' in str(data.attrs['long_name']) or 'rain' in str(data.attrs['long_name']):
                            
                            #............Rain max...........
                            
                            if self.calculate_daily_rain_max == True and self.agregate_daily == True:
                                

                                pr_max = data.resample(time='D').max(dim='time')
                                pr_max.attrs['long_name'] = 'Maximal total precipitations'
                                pr_max.attrs['units'] = 'm'
                                                           
                                message=f"var {var_num}, calculate Maximal total precipitations"
                                self.print_coord_data_and_name('pr_max',message,idx,jdx,data)
                                
                                # pr_max = pr_max.dropna(dim='time')
                                time = np.array(pr_max['time'])

                                new_row = pd.DataFrame({
                                    'Variable': [f'{pr_max.long_name} in {pr_max.units}'],
                                    'name': ['pr_max'],
                                    'data_norm': [np.array((pr_max-np.min(pr_max))/(np.nanmax(pr_max)-np.min(pr_max)))],
                                    'data_norm_centree': [np.array((pr_max-np.nanmean(pr_max))/(np.nanstd(pr_max)))],
                                    'data': [np.array(pr_max)],
                                    'time': [time],
                                })
                                
                                self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                                if self.calculate_daily_rain_cumu ==False:
                                    continue
                                   
                            #............Rain cumulative...........
                                         
                            if self.calculate_daily_rain_cumu == True:
                                
                                var_num = len(self.data_all['Variable'])+1

                                pr_cu = data.resample(time="D").sum(dim='time')
                                pr_cu.attrs['long_name'] = 'Daily cumulative total precipitations'
                                pr_cu.attrs['units'] = 'm'
                                
                                message=f"var {var_num}, calculate cumulative total precipitations"
                                self.print_coord_data_and_name('pr_cum',message,idx,jdx,data)
                                
                                # pr_cu = pr_cu.dropna(dim='time')
                                time = np.array(pr_cu['time'])

                                new_row = pd.DataFrame({
                                    'Variable': [f'{pr_cu.long_name} in {pr_cu.units}'],
                                    'name': ['pr_cum'],
                                    'data_norm': [np.array((pr_cu-np.min(pr_cu))/(np.nanmax(pr_cu)-np.min(pr_cu)))],
                                    'data_norm_centree': [np.array((pr_cu-np.nanmean(pr_cu))/(np.nanstd(pr_cu)))],
                                    'data': [np.array(pr_cu)],
                                    'time': [time],
                                })
                                
                                self.data_all = pd.concat([self.data_all, new_row], ignore_index=True)
                                continue
                        
                        #------------------------------------------------------#

                        #-------------|All classic var treatment|--------------#
                                            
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
                        
                        #------------------------------------------------------#

        # Define the desired order of variables
        desired_order = [
            "wind_speed_10m in m/s",
            "wind_dir_10m in degrees",
            "Geopotential in m**2 s**-2",
            "Specific humidity in kg kg**-1",
            "Relative humidity in %",
            "Surface net short-wave (solar) radiation in J m**-2",
            "Surface pressure in Pa",
            "Maximal total precipitations in m",
            "Daily cumulative total precipitations in m",
            "Total cloud cover in (0 - 1)",
            "wind_speed in m/s",
            "wind_dir in degrees",
            "Temperature gradient in K/km",
            "Maximal 2m temperature",
            "Minimal 2m temperature"
        ]

        missing_vars = set(desired_order) - set(self.data_all['Variable'])
        if missing_vars:
            print(f"Warning: The following variables are missing and will not be included in the sorted DataFrame: {missing_vars}")

        # Create a mapping from the current variable names to their index in the desired order
        desired_order_mapping = {var: idx for idx, var in enumerate(desired_order)}

        # Sort the DataFrame based on the desired order
        df_sorted = self.data_all.copy().iloc[self.data_all['Variable'].map(desired_order_mapping).argsort()]

        # Reset the index to reflect the new order
        df_sorted.reset_index(drop=True, inplace=True)

        # Display the updated DataFrame
        self.data_all = df_sorted
        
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