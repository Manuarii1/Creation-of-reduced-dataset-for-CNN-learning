#%%----------------------------------------------/classic METHOD/------------------------------------
# Manuarii Vazquez Ballesta 28 March 2024.


#=======================#
#       IMPORTS         #
#=======================#

import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import sys
import numpy as np
import pandas as pd
# import metpy.calc as mc
# import metpy.units as mu
import seaborn as sns
from scipy import stats
import pickle

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../Sampling_code_working/Utils')))
import open_data

mpl.rcParams['savefig.bbox'] = 'tight'

from IPython import get_ipython
get_ipython().run_line_magic('matplotlib', 'qt5')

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

class WeatherSampling:

    def __init__(self, num_variables, num_intervals, lon, lat, input_path, out_path_figure, out_path_sample, 
                period, site, pickle_file_path, keep=False, calculation_gradient_pressure_level_used=925, agregate_daily=True, calculate_daily_tmax_min=True, calculate_daily_rain_max=True, calculate_daily_rain_cumu=True, 
                increment_TR=1, increment_maximin=1, date_same_wrf=False, wrf_dataset="F:/NUWA/DATA/PROCESSED/DATA_21_24/d03_HR.nc"):
        
        self.num_variables = num_variables
        self.num_intervals = num_intervals

        self.lon = lon
        self.lat = lat
        self.input_path = input_path
        self.out_path_figure = out_path_figure
        self.out_path_sample = out_path_sample
        self.keep = keep
        self.calculation_gradient_pressure_level_used = calculation_gradient_pressure_level_used
        self.increment_TR = increment_TR
        self.increment_maximin = increment_maximin
        self.period = period
        self.site = site
        self.calculate_daily_tmax_min = calculate_daily_tmax_min
        self.calculate_daily_rain_max = calculate_daily_rain_max
        self.calculate_daily_rain_cumu = calculate_daily_rain_cumu
        self.agregate_daily = agregate_daily
        self.date_same_wrf = date_same_wrf
        self.wrf_dataset = wrf_dataset
        self.data_all=None
        self.pickle_file_path = pickle_file_path

    #=======================#
    #      PLOT_STUFF       #
    #=======================#
        
    def plot_pdf(self, classic_sample_scale, save_fig):

        data = self.data_all['data']
        # Plot the scatter plot of classic_sample
        for var in range(self.num_variables):
            
            fig, ax = plt.subplots()
            var_name = self.data_all['name'][var]

            # Plot PDF for File 1
            sns.histplot(data[var], kde=True, color='blue',stat="probability", ax=ax, alpha=0.5, bins=40)
            for i in range(len(classic_sample_scale)):
                ax.scatter(classic_sample_scale[i][var], 0, color='red', marker='o', s=70)
            
            # for i in range(100):
            #     for j in range(100):
            #         ax.add_patch(plt.Rectangle((i / self.num_intervals, j / self.num_intervals),
            #                                 1 / self.num_intervals, 1 / self.num_intervals,
            #                                 fill=None, edgecolor='black'))
                    
            ax.set_title(f"PDF - {var_name}", fontsize=14)
            ax.set_xlabel(f"{var_name}", fontsize=14)
            ax.set_ylabel("Density", fontsize=14)
            if 'precipitations' in str(self.data_all['Variable'][var]):
                ax.set_ylim(0, 0.8)
            if 'Rain' in str(self.data_all['Variable'][var]):
                ax.set_ylim(0, 0.8)

            # increase label of ticks :
            ax.xaxis.set_tick_params(labelsize=14)
            ax.yaxis.set_tick_params(labelsize=14)
            plt.savefig(f'{save_fig}/hist of {var_name}.png')  # You can use different file formats such as .png, .jpg, .pdf, etc.
            # plt.close()
            # fig, ax = plt.subplots()

            # sns.histplot(data[var], kde=True, color='blue', ax=ax, alpha=0.5, stat="density", label='raw_data')
            # sns.histplot(classic_sample_scale[:,var], kde=True, color='red', ax=ax, alpha=0.5, stat="density", bins=20, label='Sample')
            # plt.legend()
            # if 'precipitations' in str(self.data_all['Variable'][var]):
            #     ax.set_ylim(0, 400)
            # plt.savefig(f'{save_fig}{self.num_intervals} classes and {self.num_variables} var/classic_hist of {var_name}.png')  # You can use different file formats such as .png, .jpg, .pdf, etc.

        plt.close('all')

    def plotclassic(self, classic_sample, classic_sample_scale, save_fig):

        """
        Generate a plot to visualize, how the point are in space.
        """

        if self.num_variables == 2:

            # Plot the grid containing intervals
            fig, ax = plt.subplots()
            for i in range(self.num_intervals):
                for j in range(self.num_intervals):
                    ax.add_patch(plt.Rectangle((i / self.num_intervals, j / self.num_intervals),
                                            1 / self.num_intervals, 1 / self.num_intervals,
                                            fill=None, edgecolor='black'))

            # Plot the scatter plot of classic_sample
            for i in range(len(classic_sample)):
                ax.scatter(classic_sample[i][0], classic_sample[i][1], color='red', marker='o')

            var1, var2 = self.data_all['Variable'][0], self.data_all['Variable'][1]
            # Set axis labels and title
            ax.set_xlabel(f'{var1}')
            ax.set_ylabel(f'{var2}')
            ax.set_title('Upgraded Latin Hypercube Sampling')

            # Set aspect ratio to 'equal' for a square grid
            ax.set_aspect('equal') 

        if self.num_variables == 3:

            # Create a 3D axis
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')

            # Plot the point
            for i in range(len(classic_sample)):
                ax.scatter(classic_sample[i][0], classic_sample[i][1], classic_sample[i][2], color='red', marker='o')
                ax.plot([classic_sample[i][0], classic_sample[i][0]], [classic_sample[i][1], classic_sample[i][1]], [classic_sample[i][2], 0], linestyle='--', color='red')
                ax.plot([classic_sample[i][0], classic_sample[i][0]], [classic_sample[i][1], 0], [classic_sample[i][2], classic_sample[i][2]], linestyle='--', color='red')

            var1, var2, var3 = self.data_all['Variable'][0], self.data_all['Variable'][1], self.data_all['Variable'][2]

            # Set labels
            ax.set_xlabel(f'{var1}')
            ax.set_ylabel(f'{var2}')
            ax.set_zlabel(f'{var3}')
            # Plot the grid containing intervals
            # for i in range(self.num_intervals):
            #     for j in range(self.num_intervals):
            #         ax.plot([i / self.num_intervals, i / self.num_intervals], [j / self.num_intervals, j / self.num_intervals], [0, 1], color='black')
            #         ax.plot([i / self.num_intervals, i / self.num_intervals], [0, 1], [j / self.num_intervals, j / self.num_intervals], color='black')
            #         ax.plot([0, 1], [i / self.num_intervals, i / self.num_intervals], [j / self.num_intervals, j / self.num_intervals], color='black')
                    # Select a point

            # Set aspect ratio to 'equal' for a cubic grid
            ax.set_box_aspect([1, 1, 1])
            ax.set_aspect('auto')  # Set to 'auto' to allow equal scaling in all directions

        if self.num_variables > 1:

            # Plot the grid containing intervals
            data = self.data_all['data']
            made = []

            for var1 in range(self.num_variables):
                for var2 in range(self.num_variables):

                    data1 = self.data_all['data'][var1]           
                    data2 = self.data_all['data'][var2]
                    data1 = data1.dropna(dim='time')
                    data2 = data2.dropna(dim='time')

                    if len(data1) < len(data2):
                        data2 = data2.sel(time=slice(np.array(data1['time'][0]),np.array(data1['time'][-1])))
                    if len(data1) > len(data2):
                        data1 = data1.sel(time=slice(np.array(data2['time'][0]),np.array(data2['time'][-1])))

                    fig, ax = plt.subplots()
                    if [var1,var2] not in made and [var2,var1] not in made:
                        if var1 is not var2:

                            # Scatter plot
                            scatter_plot = ax.scatter(np.array(data1), np.array(data2), label="Scatter Plot", color='blue', alpha=0.5)
                            # Plot the scatter plot of classic_sample
                            for i in range(len(classic_sample_scale)):
                                ax.scatter(classic_sample_scale[i][var1], classic_sample_scale[i][var2], color='red', marker='o')

                            # for i in range(self.num_intervals):
                            #     for j in range(self.num_intervals):

                            #         start = (i / self.num_intervals) * (np.nanmax(data[var1])-np.nanmin(data[var1])) + np.nanmin(data[var1])
                            #         end = (j / self.num_intervals) * (np.nanmax(data[var2])-np.nanmin(data[var2])) + np.nanmin(data[var2])
                            #         step_1 = (1 / self.num_intervals)* (np.nanmax(data[var1])-np.nanmin(data[var1]))
                            #         step_2 = (1 / self.num_intervals)* (np.nanmax(data[var2])-np.nanmin(data[var2]))
                            #         ax.add_patch(plt.Rectangle((start, end),
                            #                                 step_1, step_2,
                            #                                 fill=None, edgecolor='black'))

                            # m, b = np.polyfit(np.array(data1), np.array(data2), 1)
                            # regression_line_y = m * data1 + b
                            # regression_line, = ax.plot(data1, regression_line_y, label="Regression Line", color='red')

                            # Calculate correlation coefficient
                            # correlation_coefficient = np.corrcoef(np.array(data1), np.array(data2))[0, 1]

                            # Display correlation coefficient in the label
                            # corr_label_text = f"Correlation: {correlation_coefficient:.4f}"
                            
                            var_1, var_2 = self.data_all['name'][var1], self.data_all['name'][var2]

                            ax.set_xlabel(f'{var_1}')
                            ax.set_ylabel(f'{var_2}')
                            ax.set_title(f"Scatter Plot: {var1} vs {var2}")
                            ax.legend()
                            ax.grid(True)
                            # ax.text(np.min(data1), np.mean(data2), f'R = {correlation_coefficient:.4f}', fontsize=12, color='red')

                            # print(f'saving file for {var_1} and {var_2}')
                            plt.savefig(f'{save_fig} {var_1} and {var_2}.png')  # Change the file extension as needed
                            
                            # plt.close(fig)
                            made.append([var1,var2])
                            
    def month_hist(self, event, save_fig):

        # Convert the "event" array to a pandas DataFrame
        df = pd.DataFrame({'event': event.ravel()})

        # Convert the "event" column to datetime
        df['event'] = pd.to_datetime(df['event'])

        # Extract the month from the "event" column
        df['month'] = df['event'].dt.month
        # Create a figure and axes
        plt.figure(figsize=(10, 6))

        # Map numerical month values to month names
        month_map = {
            1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun',
            7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec'
        }

        # Plot the histogram of event occurrences by month
        bin_edges = np.arange(1, 14) - 0.5  # Centering bins
        plt.hist(df['month'], bins=bin_edges, alpha=0.7, color='skyblue', edgecolor='black')

        # Add grid lines
        plt.grid(True, linestyle='--', alpha=0.5)

        # Add labels and title
        plt.xlabel('Month', fontsize=14)
        plt.ylabel('Occurrences', fontsize=14)
        plt.title('Histogram of Event Occurrences by Month',fontsize=14)

        # Set x-tick labels to month names
        plt.xticks(range(1, 13), [month_map[month] for month in range(1, 13)], fontsize=14)
        plt.yticks(fontsize=14)

        # Show the plot
        plt.tight_layout()
        plt.savefig(f'{save_fig}/month_hist_{self.num_intervals}.png')  # You can use different file formats such as .png, .jpg, .pdf, etc.
        plt.close('all')
        # plt.figure()
        # # Extract year
        # df['year'] = df['event'].dt.year

        # # Calculate the number of days compared to the beginning of each year
        # df['day_of_year'] = df['event'].dt.dayofyear

        # # Plot all points
        # plt.scatter(df['year'], df['day_of_year'], label='All Points')

        # # Plot pairs of points within each year spaced less than 3 days apart in red
        # for year in df['year'].unique():
        #     year_data = df[df['year'] == year]  # Subset data for the current year
        #     year_data_sorted = year_data.sort_values(by='day_of_year')  # Sort by day_of_year
        #     for i in range(len(year_data_sorted) - 1):
        #         if year_data_sorted.iloc[i+1]['day_of_year'] - year_data_sorted.iloc[i]['day_of_year'] < 7:
        #             plt.scatter([year_data_sorted.iloc[i]['year'], year_data_sorted.iloc[i+1]['year']], 
        #                     [year_data_sorted.iloc[i]['day_of_year'], year_data_sorted.iloc[i+1]['day_of_year']], 
        #                     color='orange')
        #         if year_data_sorted.iloc[i+1]['day_of_year'] - year_data_sorted.iloc[i]['day_of_year'] < 3:
        #             plt.scatter([year_data_sorted.iloc[i]['year'], year_data_sorted.iloc[i+1]['year']], 
        #                     [year_data_sorted.iloc[i]['day_of_year'], year_data_sorted.iloc[i+1]['day_of_year']], 
        #                     color='red')

        # plt.xlabel('Year')
        # plt.ylabel('Day of Year')
        # plt.title('Scatter Plot of Event Occurrences by Year and Day of Year')
        # plt.grid(True, linestyle='--', alpha=0.5)
        # plt.legend(['All Points','Pairs within 8 Days','Pairs within 3 Days'])
        # plt.show()

    def plot_non_Uni(self, density, dir_name):
        
        plt.figure(figsize=(10, 6))
        plt.bar(self.data_all['name'], density, color='blue', alpha=0.7)

        # Adding titles and labels
        plt.xlabel('Variables', fontsize=12)
        plt.ylabel('Percentage', fontsize=12)
        # plt.title(f'Non unicity of samples in percentages for {self.num_intervals} intervals')
        plt.xticks(ticks=self.data_all['name'], rotation=30, ha='right', fontsize=12)  # Rotate labels 45 degrees, align to the right
        plt.ylim(0,100)
        plt.yticks(fontsize=12)
        # Show grid
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.savefig(f'{dir_name}/nonunicity_hist_{self.num_intervals}.png')  # You can use different file formats such as .png, .jpg, .pdf, etc.
        plt.close('all')

    #=======================#
    #        UTILS          #
    #=======================#

    def create_directory(self, directory_name):
        if not os.path.exists(directory_name):  # Check if the directory does not exist
            os.mkdir(directory_name)  # Create the directory
            print(f"Directory '{directory_name}' created successfully.")

    def print_infos(self):

        print(TextColor.BLUE + TextColor.BOLD + '------OPTION CHOOSE------' + TextColor.RESET)
        print(f'agregate_daily -->  {TextColor.YELLOW}{TextColor.BOLD}{self.agregate_daily}{TextColor.RESET}')
        print(f'num_var --> {TextColor.YELLOW}{TextColor.BOLD}{self.num_variables}{TextColor.RESET}')
        print(f'num_intervals --> {TextColor.YELLOW}{TextColor.BOLD}{self.num_intervals}{TextColor.RESET}')
        print(f'Site --> {TextColor.YELLOW}{TextColor.BOLD}{self.site}{TextColor.RESET}')
        print(f'longitude --> {TextColor.YELLOW}{TextColor.BOLD}{self.lon}{TextColor.RESET}')
        print(f'latitude --> {TextColor.YELLOW}{TextColor.BOLD}{self.lat}{TextColor.RESET}')
        print(f'Path --> {self.input_path}')
        print(f'increment_coverage --> {TextColor.YELLOW}{TextColor.BOLD}{self.increment_TR}{TextColor.RESET}')
        print(f'increment_maximin --> {TextColor.YELLOW}{TextColor.BOLD}{self.increment_maximin}{TextColor.RESET}')
        print(f'keep --> {TextColor.YELLOW}{TextColor.BOLD}{self.keep}{TextColor.RESET}')
        
        # print(TextColor.BLUE + TextColor.BOLD + '-------------------------' + TextColor.RESET)
        # print(f'Nombre de cases de hypercube {self.num_intervals**self.num_variables}')
        print('\n')

    def _pdist(self, x):

        """
        Calculate the pair-wise point distances of a matrix
        
        Parameters
        ----------
        x : 2d-array
            An m-by-n array of scalars, where there are m points in n dimensions.
        
        Returns
        -------
        d : array
            A 1-by-b array of scalars, where b = m*(m - 1)/2. This array contains
            all the pair-wise point distances, arranged in the order (1, 0), 
            (2, 0), ..., (m-1, 0), (2, 1), ..., (m-1, 1), ..., (m-1, m-2).
        
        Examples
        --------
        ::
        
            >>> x = np.array([[0.1629447, 0.8616334],
            ...               [0.5811584, 0.3826752],
            ...               [0.2270954, 0.4442068],
            ...               [0.7670017, 0.7264718],
            ...               [0.8253975, 0.1937736]])
            >>> _pdist(x)
            array([ 0.6358488,  0.4223272,  0.6189940,  0.9406808,  0.3593699,
                    0.3908118,  0.3087661,  0.6092392,  0.6486001,  0.5358894])
                
        """
        
        x = np.atleast_2d(x)
        assert len(x.shape)==2, 'Input array must be 2d-dimensional'
        
        m, n = x.shape
        if m<2:
            return []
        
        d = []
        for i in range(m - 1):
            for j in range(i + 1, m):
                d.append((sum((x[j, :] - x[i, :])**2))**0.5)
        
        return np.array(d)

    #=======================#
    #      GENERATOR        #
    #=======================#

    def save_data_all(self, data_all, file_path):
        with open(file_path, 'wb') as f:
            pickle.dump(data_all, f)

    def load_data_all(self, file_path):
        with open(file_path, 'rb') as f:
            data_all = pickle.load(f)
        return data_all

    #=======================#
    #         classic       #
    #=======================#

    def classic_sampling(self):
        
        stdv_max = -np.inf
        ks_min = np.inf
        p_min = -np.inf

        for opt in range(self.increment_TR): #Optimization for cells

            if self.increment_TR > 1:
                print(TextColor.CYAN + f'***** Optimization standard deviation sampling, increment: {opt} *****' + TextColor.RESET)
            
            event = []
            classic_sample = []

            # random.shuffle(hypercube_coordinates)

            #==---------------------------===[|Sample cells|]===-------------------------==#
                            
            print('Sample cells...')
            
            #__________________Latin Hypercube Sampling____________________
            
            classic_sample, classic_sample_scale, event = self.random_sampling_method()
            diff = np.zeros((self.num_variables))
            # KS_, p_value_ = np.zeros((self.num_variables)), np.zeros((self.num_variables))
            # !!  If the "increment_stdv" increment is used, below it, only the samples will be retrieved  !! #
            # !!  that maximises the smallest value obtained for the overlap rate among the 13 variables.  !! #
            
            for var in range(self.num_variables):
                diff[var] = (np.max(np.array(classic_sample)[:,var])-np.min(np.array(classic_sample)[:,var]))/(np.max(self.data_all['data_norm'][var])-np.min(self.data_all['data_norm'][var]))*100
            
                if np.min(diff) > stdv_max:
                    
                    stdv_max = np.min(diff)
                    best_save_classic_sample = classic_sample
                    best_save_classic_sample_scale = classic_sample_scale
                    best_event = event
                    print(f'Recouvrement min :  {stdv_max}')
            continue

            diff = np.zeros((self.num_variables))
            # KS_, p_value_ = np.zeros((self.num_variables)), np.zeros((self.num_variables))
            # !!  If the "increment_stdv" increment is used, below it, only the samples will be retrieved  !! #
            # !!  that maximises the smallest value obtained for the overlap rate among the 13 variables.  !! #
            
            for var in range(self.num_variables):
                diff[var] = (np.max(np.array(save_classic_sample)[:,var])-np.min(np.array(save_classic_sample)[:,var]))/(np.max(self.data_all['data_norm'][var])-np.min(self.data_all['data_norm'][var]))*100
                # KS_[var], p_value_[var] = stats.kstest(np.array(save_classic_sample)[:,var], 'uniform')
            
            # d = self._pdist(save_classic_sample)

            # diff_min = np.min(diff)
            # mindist = np.min(d)
            # KSmax = np.max(KS_)
            
            # if (diff_min * (1-KSmax)) > stdv_max:

            #     stdv_max = (diff_min * (1-KSmax))

            #     best_save_classic_sample = np.array(save_classic_sample)
            #     best_classic_sample = classic_sample
            #     best_save_classic_sample_scale = np.array(save_classic_sample_scale)
            #     best_event = np.array(save_event)
            #     print(f'Recouvrement min :  {stdv_max}')
            
            if np.min(diff) > stdv_max:
                
                stdv_max = np.min(diff)
                best_save_classic_sample = np.array(save_classic_sample)
                best_classic_sample = classic_sample
                best_save_classic_sample_scale = np.array(save_classic_sample_scale)
                best_event = np.array(save_event)
                print(f'Recouvrement min :  {stdv_max}')

            # KS_statistic, p_value = np.zeros((self.num_variables)), np.zeros((self.num_variables))
            # for var in range(self.num_variables):

            #     KS_statistic[var], p_value[var] = stats.kstest(np.array(save_classic_sample)[:,var], 'uniform')

            # if np.max(KS_statistic) < ks_min:

            #     ks_min = np.max(KS_statistic)
            #     best_save_classic_sample = np.array(save_classic_sample)
            #     best_classic_sample = classic_sample
            #     best_save_classic_sample_scale = np.array(save_classic_sample_scale)
            #     best_event = np.array(event)
            #     print(f'ks_value minmax :  {ks_min}')

        return best_save_classic_sample, best_save_classic_sample_scale, best_event

    def _classicmaximin(self):

        print('\n')
        print(TextColor.CYAN + TextColor.BOLD + '*******************************************')
        print('*_-_-_-Running classic and optimization-_-_-_-*')
        print('*******************************************' + TextColor.RESET)
        print('\n')
        maxdist = 0

        #==-----------===[|Optimization and run|]===---------------==

        for opt_maximin in range(self.increment_maximin): # Maximze the minimal distances between samples
            if self.increment_maximin >1:
                print(TextColor.CYAN + TextColor.BOLD + f'***** Optimization sampling maximin, increment : {opt_maximin} *****' + TextColor.RESET)
            classic_sample_candidate, classic_sample_scale_candidate, event_candidate= self.classic_sampling()
            d = self._pdist(classic_sample_candidate)

            if maxdist<=np.min(d): # If the actual value is higher than previous "maxdist", then we update and save sample.

                maxdist = np.min(d)
                print(f'max_dist: {maxdist}')

                classic_sample_scale = classic_sample_scale_candidate.copy()
                classic_sample = classic_sample_candidate.copy()
                event = event_candidate.copy()

                save_classic_sample = classic_sample
                save_classic_sample_scale = classic_sample_scale
                save_event = event
                np.save(f'{self.out_path_sample}classic_sampling_event_{self.num_variables}_{self.num_intervals}_{self.period}.npy',event)

        return classic_sample, classic_sample_scale, event

    def random_sampling_method(self):
        """
        Generate a random sample of n points from self.data_all for both normalized and scaled data.
        """
        if self.keep:
            # Load the indices from the file
            random_events = np.load(f'{self.out_path_sample}classic_sampling_event_{self.num_variables}_{self.num_intervals}_{self.period}.npy')

            # Retrieve the indices from the loaded file
            indices = np.where(np.isin(self.data_all['time'][0], random_events))[0]

            # Regenerate the random samples using the retrieved indices
            random_sample_norm = np.array([self.data_all['data_norm'][var][indices] for var in range(self.num_variables)]).T
            random_sample_scale = np.array([self.data_all['data'][var][indices] for var in range(self.num_variables)]).T
        
        else:
            indices = np.random.choice(len(self.data_all['time'][0]), self.num_intervals, replace=False)
            random_sample_norm = np.array([self.data_all['data_norm'][var][indices] for var in range(self.num_variables)]).T
            random_sample_scale = np.array([self.data_all['data'][var][indices] for var in range(self.num_variables)]).T
            random_events = self.data_all['time'][0][indices]
            
        return random_sample_norm, random_sample_scale, random_events

    def run_classic(self):

        self.print_infos()
        
        #==-----------===[|Load dataset|]===---------------==
        # !! Will read netcdf file that are in a same folder and create a dictionnary !! #

        # Check if the CSV file already exists
        if os.path.exists(self.pickle_file_path):
            self.data_all = self.load_data_all(self.pickle_file_path)
            print(f"Data loaded from {self.pickle_file_path}")
        else:
            self.data_all = open_data.open_data(self.input_path, self.site, self.lon, self.lat, self.period, self.agregate_daily, 
                    self.calculate_daily_tmax_min, self.calculate_daily_rain_max, self.calculate_daily_rain_cumu, 
                    self.calculation_gradient_pressure_level_used).open_data()
            self.save_data_all(self.data_all, self.pickle_file_path)

        #==-----------===[|Run classic+kmeans|]===---------------==
        # !! This is where we run classic+kmeans that will generate samples !! #
        classic_sample, classic_sample_scale, event = self._classicmaximin()

        #==-----------===[|Generate txt file with metrics|]===---------------==
        # !! Not mandatory to get Samples, it give value on recovery rate and Kolmogorov test !! #

        dir_name=f'{self.out_path_figure}{self.num_intervals} classes, random sampling and {self.num_variables} var'

        self.create_directory(dir_name)
        TR_list, KS_list, non_u_list, empty_sub_intervals_list, diff_below_25_list, diff_above_75_list = [], [], [], [], [], []

        # Define the file name
        file_name = f"{dir_name}/TR_KS_stat.txt"
        # Open the file in write mode and write the output to it
        with open(file_name, 'w') as file:
            for var in range(self.num_variables):
                var_name = self.data_all['Variable'][var]
                
                file.write(f'---------{var_name}---------\n')

                # diff = (np.std(classic_sample[:, var]) - np.std(self.data_all['data_norm'][var])) * 100 / np.std(self.data_all['data_norm'][var])
                KS_statistic, p_value = stats.kstest(classic_sample[:,var], 'uniform')
                KS_list.append(KS_statistic)
                line = f"KS: {KS_statistic}\n"  # Create a string with the variable name and difference
                file.write(line)  # Write the string to the file

                diff = (np.max(classic_sample[:,var])-np.min(classic_sample[:,var]))/(np.max(self.data_all['data_norm'][var])-np.min(self.data_all['data_norm'][var]))*100
                TR_list.append(diff)
                line = f"TR: {diff}\n"
                file.write(line)  # Write the string to the file
                
                # Calculate recovery rate for values below the 25th percentile and above the 75th percentile
                percentile_25 = np.percentile(self.data_all['data_norm'][var], 25)
                percentile_75 = np.percentile(self.data_all['data_norm'][var], 75)

                if percentile_25 != float(0):
                    # Calculate diff for values below the 25th percentile and above the 75th percentile
                    diff_below_25 = (np.max(classic_sample[classic_sample[:, var] < percentile_25, var]) - np.min(classic_sample[classic_sample[:, var] < percentile_25, var])) / (percentile_25 - np.min(self.data_all['data_norm'][var])) * 100
                else:
                    diff_below_25 = np.nan
                
                diff_below_25_list.append(diff_below_25)
                diff_above_75 = (np.max(classic_sample[classic_sample[:, var] > percentile_75, var]) - np.min(classic_sample[classic_sample[:, var] > percentile_75, var])) / (np.max(self.data_all['data_norm'][var]) - percentile_75) * 100
                diff_above_75_list.append(diff_above_75)

                line = f"TR below 25th percentile: {diff_below_25}\n"
                file.write(line)  # Write the string to the file
                line = f"TR above 75th percentile: {diff_above_75}\n"
                file.write(line)  # Write the string to the file

                file.write('\n')

        print(f"Output saved to {file_name}")

        #==-----------===[|Plots|]===---------------==
        # !! Not mandatory to get Samples, as it is just plot, you can commentarize or decommentarize !! #

        # self.plotclassic(classic_sample, classic_sample_scale, dir_name)
        self.plot_pdf(classic_sample_scale, dir_name)
        self.month_hist(event, dir_name)
        
        #==-----------===[|Check number of points for each hyperbox|]===---------------==
        # !! Not mandatory to get Samples, it's just to see if sample are alone on their own intervals !! #
        file_name = f"{dir_name}/Non-unicity_stat.txt"

        intervals = [[i / self.num_intervals, (i + 1) / self.num_intervals] for i in range(self.num_intervals)]
        print('lenght intervals for non-unicity :', len(intervals))
        
        actual_inter = []
        density = []
        with open(file_name, 'w') as file:
            for var in range(self.num_variables):
                var_name = self.data_all['Variable'][var]
                counts = np.zeros(len(intervals))  # Initialize counts for each interval
                for i in range(len(classic_sample)):
                    value = classic_sample[i, var]  # Get the value from classic_sample
                    for j, interval in enumerate(intervals):
                        if interval[0] <= value <= interval[1]:
                            counts[j] += 1

                # Finding counts greater than 1
                counts_greater_than_2 = counts[counts > 1]
                # Calculating percentage
                percentage_counts_greater_than_2 = (np.sum(counts_greater_than_2)/ self.num_intervals) * 100
                non_u_list.append(percentage_counts_greater_than_2)
                line = f"{var_name} NonUnicity: {percentage_counts_greater_than_2}\n"  # Create a string with the variable name and difference
                file.write(line)  # Write the string to the file

                density.append(percentage_counts_greater_than_2)
                
                # Count empty intervals
                empty_intervals_count = (np.sum(counts == 0)/self. num_intervals)*100
                line = f"{var_name} Emptyintervals: {empty_intervals_count}\n"  # Create a string with the variable name and difference
                file.write(line)  # Write the string to the file
                empty_sub_intervals_list.append(empty_intervals_count)
                
        self.plot_non_Uni(density, dir_name)
        # Define the file name
        file_name = f"{dir_name}/mean_stat.txt"
        
        with open(file_name, 'w') as file:
            
            
            line = f"Mean TR: {np.round(np.mean(TR_list).astype(np.float64), 2)}\n"
            file.write(line)
            line = f"Max TR: {np.round(np.nanmax(TR_list).astype(np.float64), 2)}\n"
            file.write(line)
            line = f"Min TR: {np.round(np.nanmin(TR_list).astype(np.float64), 2)}\n"
            file.write(line)
            
            file.write("\n")
            
            line = f"Mean KS: {np.round(np.mean(KS_list), 3)}\n"
            file.write(line)
            line = f"Max KS: {np.round(np.nanmax(KS_list), 3)}\n"
            file.write(line) 
            line = f"Min KS: {np.round(np.nanmin(KS_list), 3)}\n"
            file.write(line) 
            
            file.write("\n")

            line = f"Mean Non-unicity: {np.round(np.mean(non_u_list), 2)}\n"
            file.write(line) 
            line = f"Max Non-unicity: {np.round(np.nanmax(non_u_list))}\n"
            file.write(line)
            line = f"Min Non-unicity: {np.round(np.nanmin(non_u_list))}\n"
            file.write(line)
            
            file.write("\n")
            
            line = f"Empty sub-intervals: {np.round(np.mean(empty_sub_intervals_list), 2)}\n"
            file.write(line)
            
            file.write("\n")
            
            line = f"Mean TR below 25th percentile: {np.round(np.nanmean(diff_below_25_list).astype(np.float64), 2)}\n"
            file.write(line)
            line = f"Max TR below 25th percentile: {np.round(np.nanmax(diff_below_25_list).astype(np.float64), 2)}\n"
            file.write(line)
            line = f"Min TR below 25th percentile: {np.round(np.nanmin(diff_below_25_list).astype(np.float64), 2)}\n"
            file.write(line)

            file.write("\n")
            
            line = f"Mean TR above 75th percentile: {np.round(np.mean(diff_above_75_list).astype(np.float64), 2)}\n"
            file.write(line)
            line = f"Max TR above 75th percentile: {np.round(np.nanmax(diff_above_75_list).astype(np.float64), 2)}\n"
            file.write(line)
            line = f"Min TR above 75th percentile: {np.round(np.nanmin(diff_above_75_list).astype(np.float64), 2)}\n"
            file.write(line)
            
        print(f"Output mean/max/min stat saved to {file_name}")
        
        print('\n')
        print(TextColor.GREEN + TextColor.BOLD + '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
        print('!!!!!!!!! Succesfully sample data !!!!!!!!')
        print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!' + TextColor.RESET)
        print('\n')

        
        return event

# =============================================================================
# Options
# =============================================================================

#==---------------------------===[|Option|]===-------------------------==#

root = "C:/Users/MV276930/Desktop/THESE"
keep = False # keep previous sample, from previous run --> Sequential sampling.

#__________Samples Parameters_____________
num_variables = 15  # Number of variables!
num_intervals = 100 # Number of intervals or samples at the output !

#__________Data generation parameters_________
calculate_daily_tmax_min = True # If you want to calculate daily temperature max and min.
calculate_daily_rain_max= True
calculate_daily_rain_cumu= True
agregate_daily = True # If you want to get daily data by resampling.

#__________Site and path to use_______________

site = 'cad' #ex : ['wrf', 'cad', 'gre']
input_path_Cad = "D:/DATASET/ERA5/1986-2023_Cadarache/"
# out_path_figure =  "C:/Users/MV276930/Desktop/THESE/PYTHON/FIGURES/All_analysis_version_OK_opt_TR_allinone/CNN_Train_val_samples/"
# out_path_sample = "C:/Users/MV276930/Desktop/THESE/PYTHON/SAMPLES/All_analysis_version_OK_opt_TR_allinone/CNN_Train_val_samples/"
out_path_figure =  "C:/Users/MV276930/Desktop/THESE/PYTHON/FIGURES/All_analysis_version_OK_opt_TR_allinone/Test/"
out_path_sample = "C:/Users/MV276930/Desktop/THESE/PYTHON/SAMPLES/All_analysis_version_OK_opt_TR_allinone/Test/"

#__________Increment for optimization__________
# Increment for searching best configuration.
increment_TR = 100 # Increment of maximizing the recovery rate.
increment_maximin = 1 # Increment of maximizing minimal distances from samples.

#==---------------------------===[|Run|]===-------------------------==#

if 'cad' in site.lower():
    #----CAD----
    lon = 5.767
    lat = 43.680
    # period = ('2021-01-01', '2022-04-01')
    period = ('1993', '2022')
    input_path = input_path_Cad
    #__________Data generation parameters_________
    calculation_gradient_pressure_level_used = 925 # Pressure level used for the calculation of the gradient. hPa
    out_path_figure =  f"{out_path_figure}Cadarache_Run/"
    out_path_sample = f"{out_path_sample}Cadarache_Run/"
    
pickle_file_path = os.path.join(out_path_sample, f"data_all_{period}.pkl")

#Load class
Class_classic_sampling = WeatherSampling(num_variables, num_intervals, lon, lat, input_path, out_path_figure, out_path_sample, 
                period, site, pickle_file_path, keep, calculation_gradient_pressure_level_used, agregate_daily, calculate_daily_tmax_min, calculate_daily_rain_max, calculate_daily_rain_cumu, increment_TR, increment_maximin)

# Below is path for saving figure.
Class_classic_sampling.create_directory(f'{out_path_figure}classic_sampling_{period}')
out_path_figure = f'{out_path_figure}classic_sampling_{period}/'
Class_classic_sampling.out_path_figure = out_path_figure

# if keep==False:
    
Class_classic_sampling.run_classic()

out_path_sample = [f'{out_path_sample}classic_sampling_event_{num_variables}_{num_intervals}_{period}.npy']
    
