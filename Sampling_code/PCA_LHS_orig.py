#%%
import matplotlib.pyplot as plt
import random
import os
import sys
import numpy as np
import pandas as pd
# import metpy.calc as mc
# import metpy.units as mu
import seaborn as sns
import matplotlib as mpl
mpl.rcParams['savefig.bbox'] = 'tight'
from scipy import stats
from sklearn.decomposition import PCA

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../Sampling_code_working/Utils')))
import open_data

from IPython import get_ipython
get_ipython().run_line_magic('matplotlib', 'qt5')

#--------------------/PLOT_STUFF/------------------------#
    
def plot_pdf(num_variables,  data_all, lhs_sample, lhs_sample_scale, event, option, save_fig):

    data = data_all['data']
    # Plot the scatter plot of lhs_sample
    for var in range(num_variables):
        
        fig, ax = plt.subplots()
        var_name = data_all['name'][var]

        # Plot PDF for File 1
        sns.histplot(data[var], kde=False, color='blue',stat="probability", ax=ax, alpha=0.5, bins=40)
        for i in range(len(lhs_sample_scale)):
            ax.scatter(lhs_sample_scale[i][var], 0, color='red', marker='o', s=70)
        
        # for i in range(100):
        #     for j in range(100):
        #         ax.add_patch(plt.Rectangle((i / self.num_intervals, j / self.num_intervals),
        #                                 1 / self.num_intervals, 1 / self.num_intervals,
        #                                 fill=None, edgecolor='black'))
                
        # ax.set_title(f"PDF - {var_name}", fontsize=14)
        ax.set_xlabel(f"{var_name}", fontsize=14)
        ax.set_ylabel("Density", fontsize=14)
        if 'precipitations' in str(data_all['Variable'][var]):
            ax.set_ylim(0, 0.8)
        if 'Rain' in str(data_all['Variable'][var]):
            ax.set_ylim(0, 0.8)

        # increase label of ticks :
        ax.xaxis.set_tick_params(labelsize=14)
        ax.yaxis.set_tick_params(labelsize=14)
        
        plt.savefig(f'{save_fig}/hist of {var_name}.png')  # You can use different file formats such as .png, .jpg, .pdf, etc.
        plt.close()
        
        # fig, ax = plt.subplots()

        # sns.histplot(data[var], kde=True, color='blue', ax=ax, alpha=0.5, stat="probability", label='raw_data',bins=20)
        # sns.histplot(lhs_sample_scale[:,var], kde=True, color='red', ax=ax, alpha=0.5, stat="probability", bins=20, label='Sample')
        # plt.legend()
        # if 'precipitations' in str(data_all['Variable'][var]):
        #     ax.set_ylim(0, 0.8)
        # plt.savefig(f'{save_fig}/hist of {var_name}.png')
        # plt.savefig(f'{save_fig}{num_intervals} classes/LHS_hist_fit of {var_name}.png')  # You can use different file formats such as .png, .jpg, .pdf, etc.
    if option == 'remove_tp':

        print('Reintegration of precipitation and event associated, based on previous sampled without precipitation')
        data_all = open_data(input_path, lat, lon, period, None)

        event_mask = np.isin(data_all['time'][0], event.astype('datetime64'))
        event_indices = np.where(event_mask == True)[0]
        print(event_indices)
        
        for var in range(num_variables):
            if 'precipitations' in data_all['Variable'][var]:
                var_name = data_all['name'][var]
                data= data_all['data_norm'][var]
                data_scale = data_all['data'][var]

                add_sampled = data[event_indices]
                
                file_name = f"{save_fig}/TR_lhs_orig.txt"
                with open(file_name, 'a') as file:
                    
                    file.write(f'---------{var_name}---------\n')

                    # diff = (np.std(lhs_sample[:, var]) - np.std(data_all['data_norm'][var])) * 100 / np.std(data_all['data_norm'][var])
                    # line = f"{var_name}: {diff}\n"  # Create a string with the variable name and difference
                    KS_statistic, p_value = stats.kstest(np.array(add_sampled), 'uniform')
                    line = f"KS: {KS_statistic}\n"  # Create a string with the variable name and difference
                    file.write(line)  # Write the string to the file
                    diff = (np.max(add_sampled)-np.min(add_sampled))/(np.max(data)-np.min(data))*100
                    line = f"TR: {diff}\n"
                    file.write(line)  # Write the string to the file

                    # Calculate recovery rate for values below the 25th percentile and above the 75th percentile
                    percentile_25 = np.percentile(data_all['data_norm'][var], 25)
                    percentile_75 = np.percentile(data_all['data_norm'][var], 75)

                    if percentile_25 != float(0):
                        # Calculate diff for values below the 25th percentile and above the 75th percentile
                        diff_below_25 = (np.max(add_sampled[add_sampled < percentile_25]) - np.min(add_sampled[add_sampled < percentile_25])) / (percentile_25 - np.min(data_all['data_norm'][var])) * 100
                    else:
                        diff_below_25 = np.nan
                    
                    diff_above_75 = (np.max(add_sampled[add_sampled > percentile_75]) - np.min(add_sampled[add_sampled > percentile_75])) / (np.max(data_all['data_norm'][var]) - percentile_75) * 100

                    line = f"TR below 25th percentile: {diff_below_25}\n"
                    file.write(line)  # Write the string to the file
                    line = f"TR above 75th percentile: {diff_above_75}\n"
                    file.write(line)  # Write the string to the file

                    file.write('\n')
                    
                fig, ax = plt.subplots()

                # Plot PDF for File 1
                sns.histplot(data_scale, kde=True, color='blue',stat="probability", ax=ax, alpha=0.5, bins=40)

                for i in range(len(lhs_sample_scale)):
                    ax.scatter(data_scale[event_indices[i]], 0, color='red', marker='o')
                    
                ax.set_title(f"PDF - {var_name}")
                ax.set_xlabel(f"{var_name}")
                ax.set_ylabel("Density")
                ax.set_ylim(0, 0.8)

                # increase label of ticks :
                ax.xaxis.set_tick_params(labelsize=14)
                ax.yaxis.set_tick_params(labelsize=14)
                plt.savefig(f'{save_fig}/hist of {var_name}.png')  # You can use different file formats such as .png, .jpg, .pdf, etc.
                plt.close()

    plt.close('all')

def plotlhs(num_variables, num_intervals, data_all, lhs_sample, lhs_sample_scale, option, save_fig):

    """
    Generate a plot to visualize, how the point are in space.
    """

    if num_variables == 2:

        # Plot the grid containing intervals
        fig, ax = plt.subplots()
        for i in range(num_intervals):
            for j in range(num_intervals):
                ax.add_patch(plt.Rectangle((i / num_intervals, j / num_intervals),
                                        1 / num_intervals, 1 / num_intervals,
                                        fill=None, edgecolor='black'))

        # Plot the scatter plot of lhs_sample
        for i in range(len(lhs_sample)):
            ax.scatter(lhs_sample[i][0], lhs_sample[i][1], color='red', marker='o')

        var1, var2 = data_all['Variable'][0], data_all['Variable'][1]
        # Set axis labels and title
        ax.set_xlabel(f'{var1}')
        ax.set_ylabel(f'{var2}')
        ax.set_title('Upgraded Latin Hypercube Sampling')

        # Set aspect ratio to 'equal' for a square grid
        ax.set_aspect('equal') 

    if num_variables == 3:

        # Create a 3D axis
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        # Plot the point
        for i in range(len(lhs_sample)):
            ax.scatter(lhs_sample[i][0], lhs_sample[i][1], lhs_sample[i][2], color='red', marker='o')
            ax.plot([lhs_sample[i][0], lhs_sample[i][0]], [lhs_sample[i][1], lhs_sample[i][1]], [lhs_sample[i][2], 0], linestyle='--', color='red')
            ax.plot([lhs_sample[i][0], lhs_sample[i][0]], [lhs_sample[i][1], 0], [lhs_sample[i][2], lhs_sample[i][2]], linestyle='--', color='red')

        var1, var2, var3 = data_all['Variable'][0], data_all['Variable'][1], data_all['Variable'][2]

        # Set labels
        ax.set_xlabel(f'{var1}')
        ax.set_ylabel(f'{var2}')
        ax.set_zlabel(f'{var3}')
        # Plot the grid containing intervals
        for i in range(num_intervals):
            for j in range(num_intervals):
                ax.plot([i / num_intervals, i / num_intervals], [j / num_intervals, j / num_intervals], [0, 1], color='black')
                ax.plot([i / num_intervals, i / num_intervals], [0, 1], [j / num_intervals, j / num_intervals], color='black')
                ax.plot([0, 1], [i / num_intervals, i / num_intervals], [j / num_intervals, j / num_intervals], color='black')
                # Select a point

        # Set aspect ratio to 'equal' for a cubic grid
        ax.set_box_aspect([1, 1, 1])
        ax.set_aspect('auto')  # Set to 'auto' to allow equal scaling in all directions

    if num_variables > 1:
        if option == 'remove_tp':

            print('Reintegration of precipitation and event associated, based on previous sampled without precipitation')
            data_all = open_data.open_data(input_path, site, lon, lat, period, agregate_daily, 
                    calculate_daily_tmax_min, calculate_daily_rain_max, calculate_daily_rain_cumu, 
                    calculation_gradient_pressure_level_used).open_data()            

            event_mask = np.isin(data_all['time'][0],event)
            event_indices = np.where(event_mask == True)[0]
            for var in range(num_variables):
                if 'precipitations' in data_all['Variable'][var]:
                    var_name = data_all['name'][var]
                    data= data_all['data_norm'][var]
                    data_scale = data_all['data'][var]
        # Plot the grid containing intervals
        data = data_all['data']
        made = []

        for var1 in range(num_variables):
            for var2 in range(num_variables):

                data1 = data_all['data'][var1]           
                data2 = data_all['data'][var2]
                # data1 = data1.dropna(dim='time')
                # data2 = data2.dropna(dim='time')

                if len(data1) < len(data2):
                    data2 = data2.sel(time=slice(np.array(data1['time'][0]),np.array(data1['time'][-1])))
                if len(data1) > len(data2):
                    data1 = data1.sel(time=slice(np.array(data2['time'][0]),np.array(data2['time'][-1])))

                fig, ax = plt.subplots()
                if [var1,var2] not in made and [var2,var1] not in made:
                    if var1 is not var2:

                        # Scatter plot
                        scatter_plot = ax.scatter(np.array(data1), np.array(data2), color='blue', alpha=0.5)
                        # Plot the scatter plot of lhs_sample
                        for i in range(len(lhs_sample_scale)):
                            ax.scatter(lhs_sample_scale[i][var1], lhs_sample_scale[i][var2], color='red', marker='o')

                        for i in range(num_intervals):
                            for j in range(num_intervals):

                                start = (i / num_intervals) * (np.nanmax(data[var1])-np.nanmin(data[var1])) + np.nanmin(data[var1])
                                end = (j / num_intervals) * (np.nanmax(data[var2])-np.nanmin(data[var2])) + np.nanmin(data[var2])
                                step_1 = (1 / num_intervals)* (np.nanmax(data[var1])-np.nanmin(data[var1]))
                                step_2 = (1 / num_intervals)* (np.nanmax(data[var2])-np.nanmin(data[var2]))
                                ax.add_patch(plt.Rectangle((start, end),
                                                        step_1, step_2,
                                                        fill=None, edgecolor='black'))

                        # m, b = np.polyfit(np.array(data1), np.array(data2), 1)
                        # regression_line_y = m * data1 + b
                        # regression_line, = ax.plot(data1, regression_line_y, label="Regression Line", color='red')

                        # Calculate correlation coefficient
                        # correlation_coefficient = np.corrcoef(np.array(data1), np.array(data2))[0, 1]

                        # Display correlation coefficient in the label
                        # corr_label_text = f"Correlation: {correlation_coefficient:.4f}"
                        
                        var_1, var_2 = data_all['name'][var1], data_all['name'][var2]

                        ax.set_xlabel(f'{var_1} (m/s)')
                        ax.set_ylabel(f'{var_2} (°)')
                        ax.set_title(f"Scatter Plot: {var1} vs {var2}")
                        ax.legend()
                        # ax.grid(True)
                        # ax.text(np.min(data1), np.mean(data2), f'R = {correlation_coefficient:.4f}', fontsize=12, color='red')

                        print(f'saving file for {var_1} and {var_2}')
                        plt.savefig(f'{save_fig} {var_1} and {var_2}.png')  # Change the file extension as needed
                        
                        plt.close(fig)
                        made.append([var1,var2])       
                        
def month_hist(event, num_variables, num_intervals, save_fig):

    print('Creating monthly histogram figure...')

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
    # plt.title('Histogram of Event Occurrences by Month', fontsize=14)

    # Set x-tick labels to month names
    plt.xticks(range(1, 13), [month_map[month] for month in range(1, 13)], fontsize=14)
    plt.yticks(fontsize=14)
    
    # Show the plot
    plt.tight_layout()
    plt.savefig(f'{save_fig}/month_hist_{num_intervals}.png')  # You can use different file formats such as .png, .jpg, .pdf, etc.

def plot_non_Uni(density, dir_name, data_all, num_intervals):
    
    plt.figure(figsize=(10, 6))
    plt.bar(data_all['name'], density, color='blue', alpha=0.7)

    # Adding titles and labels
    plt.xlabel('Variables', fontsize=12)
    plt.ylabel('Percentage', fontsize=12)
    # plt.title(f'Non unicity of samples in percentages for {self.num_clusters} intervals')
    plt.xticks(ticks=data_all['name'], rotation=30, ha='right', fontsize=12)  # Rotate labels 45 degrees, align to the right
    plt.ylim(0,100)
    plt.yticks(fontsize=12)
    # Show grid
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig(f'{dir_name}/nonunicity_hist_{num_intervals}.png')  # You can use different file formats such as .png, .jpg, .pdf, etc.
    plt.close('all')

#--------------------/UTILS/-----------------------------#

def create_directory(directory_name):
    if not os.path.exists(directory_name):  # Check if the directory does not exist
        os.mkdir(directory_name)  # Create the directory
        print(f"Directory '{directory_name}' created successfully.")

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

def print_infos(num_variables, num_intervals, lon, lat, input_path, keep, remove, increment_stdv, increment_maximin):


    print(TextColor.BLUE + TextColor.BOLD + '------OPTION CHOOSE------' + TextColor.RESET)
    print(f'num_var --> {TextColor.YELLOW}{TextColor.BOLD}{num_variables}{TextColor.RESET}')
    print(f'num_intervals --> {TextColor.YELLOW}{TextColor.BOLD}{num_intervals}{TextColor.RESET}')
    print(f'longitude --> {TextColor.YELLOW}{TextColor.BOLD}{lon}{TextColor.RESET}')
    print(f'latitude --> {TextColor.YELLOW}{TextColor.BOLD}{lat}{TextColor.RESET}')
    print(f'Path --> {input_path}')
    print(f'increment_stdv --> {TextColor.YELLOW}{TextColor.BOLD}{increment_stdv}{TextColor.RESET}')
    print(f'increment_maximin --> {TextColor.YELLOW}{TextColor.BOLD}{increment_maximin}{TextColor.RESET}')
    print(f'Remove --> {TextColor.YELLOW}{TextColor.BOLD}{remove}{TextColor.RESET}')
    # print(f'increment --> {TextColor.YELLOW}{TextColor.BOLD}{increment}{TextColor.RESET}')
    print(f'keep --> {TextColor.YELLOW}{TextColor.BOLD}{keep}{TextColor.RESET}')
    print(TextColor.BLUE + TextColor.BOLD + '-------------------------' + TextColor.RESET)
    print('\n')

    print(f'Nombre de cases de hypercube {num_intervals**num_variables}')

def find_interval(value, intervals):
    for interval in intervals:
        if interval[0] <= value <= interval[1]:
            return interval

def is_array_present(array, array_list):
    """
    Check if the array is already present in the list of arrays.
    """
    for existing_array in array_list:
        if np.array_equal(array, existing_array):
            return True
    return False

#------------------/GENERATOR/---------------------------#

def load_save(save_file_path, num_intervals):

    """
    Load the previous sample.
    """
    intervals = generate_intervals(num_intervals)
    nb_inter = np.shape(intervals)[0]
    pr_lhs_sample = np.load(save_file_path)
    pr_interval_all = []

    # if len(pr_lhs_sample[0]) <= nb_inter:

    for j in range(len(pr_lhs_sample[:])):
        pr_interval = []
        for i in range(len(pr_lhs_sample[0])):
            pr_interval.append(find_interval(pr_lhs_sample[j][i], intervals))
        pr_interval_all.append(pr_interval)

    return pr_interval_all, pr_lhs_sample

def generate_intervals(num_intervals):
    """
    Generate all possible intervals in a hypercube for the given number of intervals.
    """
    intervals = [[i / num_intervals, (i + 1) / num_intervals] for i in range(num_intervals)]
    return intervals

def occurence(directory,  data_all, num_variables, num_intervals, lat, lon, file_path, activate_PCA, number_pca, pca_data_normalized, use_standardize_centrered):
    """
    Voir l'occurence de certain événements météo par rapport au nombre d'intervalles ou classes qui
    seront définit --> Permet d'éliminer les situations improbables (ex : anticyclones et forte pluie)

    """
    print('\n')
    print(TextColor.MAGENTA + TextColor.BOLD + '~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')
    print('Filling hypercube with dataset')
    print('~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~' + TextColor.RESET)
    print('\n')

    
    if not activate_PCA:
        data_all = data_all['data_norm']

        print('Filling hypercube with meteorological dataset...')
        intervals = generate_intervals(num_intervals)
        
        corresponding_coordinates = []

        for t in range(0,len(data_all[0])):
            choose_intervals = []
            for var in range(num_variables):
                data = data_all[var][t]
            
                if not np.isnan(data) and int(data*(num_intervals))<(num_intervals-1):
                    # print(TextColor.CYAN + TextColor.BOLD + str(intervals[int(data*(num_intervals))]) + TextColor.RESET, data)
                    choose_intervals.append(intervals[int(data*(num_intervals))])

                elif not np.isnan(data) and int(data*(num_intervals)) >= (num_intervals-1):
                    # print(TextColor.CYAN + TextColor.BOLD + str(intervals[num_intervals-1]) + TextColor.RESET, data)
                    choose_intervals.append(intervals[num_intervals-1])

                # for i in range(num_intervals):
                #     if data >= intervals[i][0] and data < intervals[i][1]:
                #         choose_intervals.append(intervals[i])
                #         print(TextColor.RED + TextColor.BOLD + str(intervals[i]) + TextColor.RESET, data)

            if choose_intervals not in corresponding_coordinates and len(choose_intervals) == num_variables:

                corresponding_coordinates.append(choose_intervals)
        
        #--------------------!Comptage des événements ERA5!-------------------
        corresponding_counts = []
        corresponding_mask = []

        for n in range (0,np.shape(corresponding_coordinates)[0]):

            for var in range (0,num_variables):
                
                mask = np.logical_and(corresponding_coordinates[n][var][0] <= np.array(data_all[var]), np.array(data_all[var]) <= corresponding_coordinates[n][var][1])
                if var == 0:
                    prev_mask = mask
                else:
                    prev_mask &= mask # Wich stock only if prev_mask True is found in the same location as mask, otherwise we change True to False.
            
            unique, counts = np.unique(prev_mask, return_counts=True)
            corresponding_counts.append(counts[1])
            corresponding_mask.append(prev_mask)

        # hypercube_coordinates = generate_hypercube_coordinates(num_intervals, num_variables) # (nbr box, variables coord, intervals)
        print(f'Number of empty box : {(num_intervals**num_variables)-len(corresponding_coordinates)}')
        print(f'Number of filled box : {len(corresponding_coordinates)}')

        np.save(file_path + '_orig_',corresponding_coordinates)
        np.save(file_path + '_counts_orig_', corresponding_counts)
        np.save(file_path + '_mask_orig_', corresponding_mask)
        
    else:
        
        # pca_variable_indices = [variables.tolist().index(var) for var in variables if variables.tolist().index(var) < pca_data_normalized.shape[1]]
        # variables = pca_variable_indices

        print('Filling hypercube with meteorological dataset...')
        intervals = generate_intervals(num_intervals)
        
        corresponding_coordinates = []
        for t in range(0,len(pca_data_normalized[0])):
            choose_intervals = []
            for var in range(number_pca):
                data = pca_data_normalized[var][t]
            
                if not np.isnan(data) and int(data*(num_intervals))<(num_intervals-1):
                    # print(TextColor.CYAN + TextColor.BOLD + str(intervals[int(data*(num_intervals))]) + TextColor.RESET, data)
                    choose_intervals.append(intervals[int(data*(num_intervals))])

                elif not np.isnan(data) and int(data*(num_intervals)) >= (num_intervals-1):
                    # print(TextColor.CYAN + TextColor.BOLD + str(intervals[num_intervals-1]) + TextColor.RESET, data)
                    choose_intervals.append(intervals[num_intervals-1])

                # for i in range(num_intervals):
                #     if data >= intervals[i][0] and data < intervals[i][1]:
                #         choose_intervals.append(intervals[i])
                #         print(TextColor.RED + TextColor.BOLD + str(intervals[i]) + TextColor.RESET, data)

            if choose_intervals not in corresponding_coordinates and len(choose_intervals) == number_pca:

                corresponding_coordinates.append(choose_intervals)
        
        #--------------------!Comptage des événements ERA5!-------------------
        corresponding_counts = []
        corresponding_mask = []

        for n in range (0,np.shape(corresponding_coordinates)[0]):

            for var in range (0,number_pca):
                
                mask = np.logical_and(corresponding_coordinates[n][var][0] <= np.array(pca_data_normalized[var]), np.array(pca_data_normalized[var]) <= corresponding_coordinates[n][var][1])
                if var == 0:
                    prev_mask = mask
                else:
                    prev_mask &= mask # Wich stock only if prev_mask True is found in the same location as mask, otherwise we change True to False.
            
            unique, counts = np.unique(prev_mask, return_counts=True)

            corresponding_counts.append(counts[1])
            corresponding_mask.append(prev_mask)

        # hypercube_coordinates = generate_hypercube_coordinates(num_intervals, num_variables) # (nbr box, variables coord, intervals)
        print(f'Number of empty box : {(num_intervals**number_pca)-len(corresponding_coordinates)}')
        print(f'Number of filled box : {len(corresponding_coordinates)}')

        np.save(file_path + f'_PCA_{number_pca}_{num_intervals}_orig_',corresponding_coordinates)
        np.save(file_path + f'_PCA_{number_pca}_{num_intervals}_counts_orig_', corresponding_counts)
        np.save(file_path + f'_PCA_{number_pca}_{num_intervals}_mask_orig_', corresponding_mask)

    return corresponding_coordinates, corresponding_counts, corresponding_mask

def generate_hypercube_coordinates(num_intervals, num_variables):
    """
    Generate all coordinates of the boxes defined by the intervals in a hypercube.
    """
    intervals = generate_intervals(num_intervals)

    # Generate all combinations of intervals for each variable
    hypercube_coordinates = [[]]

    for _ in range(num_variables):
        hypercube_coordinates = [coord + [interval] for coord in hypercube_coordinates for interval in intervals]

    return hypercube_coordinates

def opt_choose(hypercube_coordinates, hypercube_counts, choose, num_variables):

    results = []
    k = 0

    for j in range(0, num_variables):

        # print('j=', j)
        count_iter = 0
        box_same_coordinates = []
        box_same_coordinates_count = []
        n = 0
        while n < len(hypercube_coordinates):
            if j < 2:
                if choose[j:j + (num_variables - 1)] == hypercube_coordinates[n][j:j + (num_variables - 1)]:

                    box_same_coordinates.append(hypercube_coordinates[n])
                    box_same_coordinates_count.append(hypercube_counts[n])
                    count_iter += 1
            else:
                if j > 2:
                    k += 1
                if choose[j:j + num_variables] == hypercube_coordinates[n][j:j + num_variables] and choose[0:k + 1] == hypercube_coordinates[n][0:k + 1]:
                    box_same_coordinates.append(hypercube_coordinates[n])
                    box_same_coordinates_count.append(hypercube_counts[n])
                    count_iter += 1
            n += 1
        
        # Create a dictionary to store results for this j
        result_dict = {

            "count_iter": count_iter,
            "box_same_coordinates": box_same_coordinates,
            "box_same_coordinates_count": box_same_coordinates_count
        }
        # Append the dictionary to the results list
        results.append(result_dict)

    return results

#----------------------/LHS/----------------------------#

def hypercube_sampling(out_path_sample, num_variables, num_intervals, limit_to_points, data_all, keep, remove, increment, period, pca_data_normalized):  
    
    """
    Generate a Latin Hypercube sample of n points with num_intervals intervals per variable.
    Choose intervals randomly and values within these intervals.

    """

    # res_max = 0
    # count_min = 0
    # count_max = 0 
    # p_min = -np.inf
    # ks_min = np.inf
    stdv_max = -np.inf
    save_choosen_coordinate = None
    # save_lhs_sample = None
    # save_lhs_sample_scale = None
    hypercube_coordinates = None
    # res_min = np.inf

    for opt in range(increment): #Optimization for cells
        if increment > 1:
            print(TextColor.CYAN + f'***** Optimization standard deviation sampling, increment: {opt} *****' + TextColor.RESET)
            
        choosen_coordinate = []
        event = []
        choosen_mask = []
        reiter = True
        print('Sample cells...')

        # while len(choosen_coordinate) != limit_to_points: #limiter à 100 points
        choosen_coordinate = []
        event = []
        choosen_mask = []
        reiter = True
        #----------------/Load authorize cells/---------------------#
        if remove == True:
            
            if activate_PCA:
                hypercube_coordinates = np.load(f'possible_box_PCA_{PCA_component}_{num_intervals}_orig_.npy').tolist()
                hypercube_counts = np.load(f'possible_box_PCA_{PCA_component}_{num_intervals}_counts_orig_.npy').tolist()
                hypercube_mask = np.load(f'possible_box_PCA_{PCA_component}_{num_intervals}_mask_orig_.npy').tolist()
                intervals = generate_intervals(num_intervals)
                if np.shape(hypercube_coordinates)[1] != PCA_component or hypercube_coordinates[0][0] not in intervals:
                    raise ValueError(f"Your empty box have not the same dimensions. Re-run the occurence ! Here hypercube have shape {np.shape(hypercube_coordinates)[1]}")
            else:
                hypercube_coordinates = np.load('possible_box_orig_.npy').tolist()
                hypercube_counts = np.load('possible_box_counts_orig_.npy').tolist()
                hypercube_mask = np.load('possible_box_mask_orig_.npy').tolist()
                intervals = generate_intervals(num_intervals)
                if np.shape(hypercube_coordinates)[1] != num_variables or hypercube_coordinates[0][0] not in intervals:
                    raise ValueError(f"Your empty box have not the same dimensions. Re-run the occurence ! Here hypercube have shape {np.shape(hypercube_coordinates)[1]}")
            
        else:
            hypercube_coordinates = generate_hypercube_coordinates(num_intervals, num_variables) # (nbr boxe, variables coord, intervals)
        
        # random.shuffle(hypercube_coordinates)
        #------------------/Load previous sample/--------------------#
        if keep == True: 
            
            print('Load previous sampling...')

            if activate_PCA:
                
                pr_interval_all, pr_lhs_sample = load_save(f'{out_path_sample}PCA_lhs_orig_sample_{PCA_component}_{num_intervals}_{period}.npy', num_intervals)
                pr_lhs_sample_scale = np.load(f'{out_path_sample}PCA_lhs_orig_sample_scale_{PCA_component}_{num_intervals}_{period}.npy')
                pr_event = np.load(f'{out_path_sample}PCA_lhs_orig_event_{PCA_component}_{num_intervals}_{period}.npy')

                pr_lhs_sample = pr_lhs_sample.tolist()
                pr_lhs_sample_scale = pr_lhs_sample_scale.tolist()
                pr_event = pr_event.tolist()
                
                print(np.shape(pr_interval_all))
                if np.shape(pr_interval_all)[1] != PCA_component:
                    raise ValueError("Your saved lhs_sample have not the same dimensions. You must used the same dimensions ! Only the number of classes can change.")
                for choose in pr_interval_all:
                    to_remove = []
                    to_remv_mask = []
                    k = 0

                    choosen_coordinate.append(choose)
                    choose_idx = hypercube_coordinates.index(choose)
                    choosen_mask.append(hypercube_mask[choose_idx])

                    hypercube_coordinates.remove(choose)
                    hypercube_mask.remove(hypercube_mask[choose_idx])

                    for j in range(0,PCA_component):
                        for n in range (0,len(hypercube_coordinates)):

                            if choose[j] == hypercube_coordinates[n][j]:
                                to_remove.append(hypercube_coordinates[n])
                                to_remv_mask.append(hypercube_mask[n])

                    if to_remove:
                        for rm in to_remove:
                            if rm in hypercube_coordinates:
                                hypercube_coordinates.remove(rm)

                        for rm in to_remv_mask:
                            if rm in hypercube_mask:
                                hypercube_mask.remove(rm)
                
                
            else:
                
                pr_interval_all, pr_lhs_sample = load_save(f'{out_path_sample}lhs_orig_sample_{num_variables}_{num_intervals}_{period}.npy', num_intervals)
                pr_lhs_sample_scale = np.load(f'{out_path_sample}lhs_orig_sample_scale_{num_variables}_{num_intervals}_{period}.npy')
                pr_event = np.load(f'{out_path_sample}lhs_orig_event_{num_variables}_{num_intervals}_{period}.npy')

                pr_lhs_sample = pr_lhs_sample.tolist()
                pr_lhs_sample_scale = pr_lhs_sample_scale.tolist()
                pr_event = pr_event.tolist()
                
                if np.shape(pr_interval_all)[1] != num_variables:
                    raise ValueError("Your saved lhs_sample have not the same dimensions. You must used the same dimensions ! Only the number of classes can change.")
                for choose in pr_interval_all:
                    to_remove = []
                    to_remv_mask = []
                    k = 0

                    choosen_coordinate.append(choose)
                    choose_idx = hypercube_coordinates.index(choose)
                    choosen_mask.append(hypercube_mask[choose_idx])

                    hypercube_coordinates.remove(choose)
                    hypercube_mask.remove(hypercube_mask[choose_idx])

                    for j in range(0,num_variables):
                        for n in range (0,len(hypercube_coordinates)):

                            if choose[j] == hypercube_coordinates[n][j]:
                                to_remove.append(hypercube_coordinates[n])
                                to_remv_mask.append(hypercube_mask[n])

                    if to_remove:
                        for rm in to_remove:
                            if rm in hypercube_coordinates:
                                hypercube_coordinates.remove(rm)

                        for rm in to_remv_mask:
                            if rm in hypercube_mask:
                                hypercube_mask.remove(rm)

        #-----------------/Sample cells/------------------------------#
                        
        Size_hypercube = len(hypercube_coordinates)

        if activate_PCA:
            for _ in range(Size_hypercube):


                if hypercube_coordinates:

                    k = 0
                    min_count = np.inf
                    choose = random.choice(hypercube_coordinates)

                    choosen_coordinate.append(choose)

                    if remove == True:
                        choose_idx = hypercube_coordinates.index(choose)
                        choosen_mask.append(hypercube_mask[choose_idx])
                        hypercube_mask.remove(hypercube_mask[choose_idx])
                        to_remv_mask = []

                    hypercube_coordinates.remove(choose)

                    to_remove = []
                    
                    #[[[]]]! Suppress same axes coordinates as previous sample ![[[]]]

                    for j in range(0,PCA_component):
                        for n in range (0,len(hypercube_coordinates)):

                            if choose[j] == hypercube_coordinates[n][j]:
                                to_remove.append(hypercube_coordinates[n])
                                if remove == True:
                                    to_remv_mask.append(hypercube_mask[n])

                    if to_remove:
                        for rm in to_remove:
                            if rm in hypercube_coordinates:
                                hypercube_coordinates.remove(rm)

                        if remove == True:
                            for rm in to_remv_mask:
                                if rm in hypercube_mask:
                                    hypercube_mask.remove(rm)
                else:
                    break
        else:
            for _ in range(Size_hypercube):


                if hypercube_coordinates:

                    k = 0
                    min_count = np.inf
                    choose = random.choice(hypercube_coordinates)

                    choosen_coordinate.append(choose)

                    if remove == True:
                        choose_idx = hypercube_coordinates.index(choose)
                        choosen_mask.append(hypercube_mask[choose_idx])
                        hypercube_mask.remove(hypercube_mask[choose_idx])
                        to_remv_mask = []

                    hypercube_coordinates.remove(choose)

                    to_remove = []
                    
                    #[[[]]]! Suppress same axes coordinates as previous sample ![[[]]]

                    for j in range(0,num_variables):
                        for n in range (0,len(hypercube_coordinates)):

                            if choose[j] == hypercube_coordinates[n][j]:
                                to_remove.append(hypercube_coordinates[n])
                                if remove == True:
                                    to_remv_mask.append(hypercube_mask[n])

                    if to_remove:
                        for rm in to_remove:
                            if rm in hypercube_coordinates:
                                hypercube_coordinates.remove(rm)

                        if remove == True:
                            for rm in to_remv_mask:
                                if rm in hypercube_mask:
                                    hypercube_mask.remove(rm)
                else:
                    break
        
        save_choosen_coordinate = choosen_coordinate
        save_choosen_mask = choosen_mask

    #-------------------/Sample point/--------------------#

        maxmini = 0

        if save_choosen_coordinate is not None:
            print('\n')
            print(TextColor.GREEN + f'Sampling obtain a total points of {len(save_choosen_coordinate)}' + TextColor.RESET)
            print('\n')
            print('Sample point...')

            lhs_sample = []
            lhs_sample_scale = []
            lhs_sample_dim_PCA = []
            choosen_coordinate = save_choosen_coordinate
            
            if activate_PCA:
                for n in range (0,np.shape(choosen_coordinate)[0]):

                    point = []
                    point_PCA = []
                    point_scale = []

                    if remove == True:
                        unique, counts = np.unique(save_choosen_mask[n], return_counts=True)
                        All_possible_index = np.arange(counts[1])
                        indice_choosen = random.choice(All_possible_index.tolist()) # Get the point in time series

                        for var in range (0,num_variables): # Get the values for each variables

                            data = data_all['data_norm'][var][save_choosen_mask[n]]
                            value = np.array(data[indice_choosen])
                            value_scale = value*(np.nanmax(data_all['data'][var])-np.nanmin(data_all['data'][var])) + np.nanmin(data_all['data'][var])
                            
                            point.append(value)
                            point_scale.append(value_scale)
                            
                        time = data_all['time'][var][save_choosen_mask[n]]
                        event.append(time[indice_choosen])
                        
                        for var in range (0,PCA_component):
                            
                            data = pca_data_normalized[var][save_choosen_mask[n]]
                            value = np.array(data[indice_choosen])
                            point_PCA.append(value)

                    lhs_sample_dim_PCA.append(point_PCA)
                    lhs_sample.append(point) #Get the point of n coordinates, for one box selected
                    lhs_sample_scale.append(point_scale)
                    
            else:
            
                for n in range (0,np.shape(choosen_coordinate)[0]):

                    point = []
                    point_scale = []

                    if remove == True:
                        unique, counts = np.unique(save_choosen_mask[n], return_counts=True)
                        All_possible_index = np.arange(counts[1])
                        indice_choosen = random.choice(All_possible_index.tolist()) # Get the point in time series

                        for var in range (0,num_variables): # Get the values for each variables

                            data = data_all['data_norm'][var][save_choosen_mask[n]]
                            value = np.array(data[indice_choosen])
                            value_scale = value*(np.nanmax(data_all['data'][var])-np.nanmin(data_all['data'][var])) + np.nanmin(data_all['data'][var])
                            
                            point.append(value)
                            point_scale.append(value_scale)
                            
                        time = data_all['time'][var][save_choosen_mask[n]]
                        event.append(time[indice_choosen])

                    else:
                        for var in range (0,num_variables):
                    
                            value = random.uniform(choosen_coordinate[n][var][0], choosen_coordinate[n][var][1])
                            value_scale = value*(np.nanmax(data_all['data'][var])-np.nanmin(data_all['data'][var])) + np.nanmin(data_all['data'][var])
                            point.append(value)
                            point_scale.append(value_scale)


                    lhs_sample.append(point) #Get the point of n coordinates, for one box selected
                    lhs_sample_scale.append(point_scale)

        else:
            
            lhs_sample = pr_lhs_sample
            lhs_sample_scale = pr_lhs_sample_scale
            event = pr_event
            
        # KS_statistic, p_value = np.zeros((num_variables)), np.zeros((num_variables))
        # for var in range(num_variables):

        #     KS_statistic[var], p_value[var] = stats.kstest(np.array(lhs_sample)[:,var], data_all['data_norm'][var])

        # if np.max(KS_statistic) < ks_min:

        #     ks_min = np.max(KS_statistic)
        #     best_save_lhs_sample = np.array(lhs_sample)
        #     best_save_lhs_sample_scale = np.array(lhs_sample_scale)
        #     best_event = np.array(event)
        #     print(f'ks minmax :  {ks_min}')

        diff = np.zeros((num_variables))

        for var in range(num_variables):
            diff[var] = (np.max(np.array(lhs_sample)[:,var])-np.min(np.array(lhs_sample)[:,var]))/(np.max(data_all['data_norm'][var])-np.min(data_all['data_norm'][var]))*100
        
        if np.min(diff) > stdv_max:
            
            if activate_PCA:
                best_save_lhs_sample_dim_PCA = np.array(lhs_sample_dim_PCA)
            
            stdv_max = np.min(diff)
            best_save_lhs_sample = np.array(lhs_sample)
            best_save_lhs_sample_scale = np.array(lhs_sample_scale)
            best_event = np.array(event)
            print(f'Recouvrement min :  {stdv_max}')

    #-------------/Saving/-------------#
    if keep == False:
        print('Saving file...')
        if activate_PCA:
            np.save(f'{out_path_sample}PCA_lhs_orig_sample_{PCA_component}_{num_intervals}_{period}.npy', best_save_lhs_sample_dim_PCA)
            np.save(f'{out_path_sample}PCA_lhs_orig_sample_scale_{PCA_component}_{num_intervals}_{period}.npy', best_save_lhs_sample_scale)
            np.save(f'{out_path_sample}PCA_lhs_orig_event_{PCA_component}_{num_intervals}_{period}.npy', best_event)
        else:
            np.save(f'{out_path_sample}lhs_orig_sample_{num_variables}_{num_intervals}_{period}.npy', best_save_lhs_sample)
            np.save(f'{out_path_sample}lhs_orig_sample_scale_{num_variables}_{num_intervals}_{period}.npy', best_save_lhs_sample_scale)
            np.save(f'{out_path_sample}lhs_orig_event_{num_variables}_{num_intervals}_{period}.npy', best_event)

    return best_save_lhs_sample, best_save_lhs_sample_scale, best_event

def _pdist(x):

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

def _lhsmaximin(input_path, out_path_sample, data_all, num_variables, num_intervals, limit_to_points, lat, lon, 
                increment_stdv, increment_maximin, keep, period, activate_PCA, PCA_component, pca_data_normalized, use_standardize_centrered):

    print('\n')
    print(TextColor.CYAN + TextColor.BOLD + '*******************************************')
    print('*_-_-_-Running LHS and optimization-_-_-_-*')
    print('*******************************************' + TextColor.RESET)
    print('\n')

    maxdist = 0
    corresponding_coordinates, corresponding_counts, corresponding_mask = occurence(input_path, data_all, num_variables, num_intervals, lat, lon, 'possible_box', activate_PCA, PCA_component, pca_data_normalized, use_standardize_centrered)

    # Maximize the minimum distance between points
    for opt_maximin in range(increment_maximin):
        if increment_maximin >1:
            print(TextColor.CYAN + TextColor.BOLD + f'***** Optimization sampling maximin, increment : {opt_maximin} *****' + TextColor.RESET)

        lhs_sample_candidate, lhs_sample_scale_candidate, event_candidate= hypercube_sampling(out_path_sample, num_variables, num_intervals, limit_to_points, data_all, keep, remove, increment_stdv, period, pca_data_normalized)
        
        d = _pdist(lhs_sample_candidate)
        if maxdist<np.min(d):
            maxdist = np.min(d)
            lhs_sample = lhs_sample_candidate.copy()
            lhs_sample_scale = lhs_sample_scale_candidate.copy()
            event = event_candidate.copy()

    # lhs_sample, lhs_sample_scale, event = hypercube_sampling(data_all, keep, remove, increment_stdv, num_points, option)

    print('\n')
    print(TextColor.GREEN + f'Best maxmini distance of {round(maxdist,3)}' + TextColor.RESET)
    print('\n')
    print(TextColor.GREEN + TextColor.BOLD + '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
    print('!!!!!!!!! Succesfully sample data !!!!!!!!')
    print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!' + TextColor.RESET)

    return lhs_sample, lhs_sample_scale, event
    
def run_lhs(num_variables, num_intervals, limit_to_points, option, site, lon, lat, input_path, out_path_figure, out_path_sample, keep =False, remove =False, increment_stdv=1, increment_maximin=1, period=None,
            calculate_daily_rain_cumu=True, calculate_daily_rain_max=True, calculate_daily_tmax_min=True, agregate_daily=True, calculation_gradient_pressure_level_used=925, activate_PCA=False, PCA_component=3,
            use_standardize_centrered=True):

    print_infos(num_variables, num_intervals, lon, lat, input_path, keep, remove, increment_stdv, increment_maximin)
    
    data_all = open_data.open_data(input_path, site, lon, lat, period, agregate_daily, 
            calculate_daily_tmax_min, calculate_daily_rain_max, calculate_daily_rain_cumu, 
            calculation_gradient_pressure_level_used).open_data()
    
    if option == 'remove_tp':

        # Convert to a string array
        variable_array = np.array(data_all['Variable'], dtype=str)

        # Find indices where 'precipitation' is a substring
        precipitation_indices = np.where(np.char.find(variable_array, 'precipitation') != -1)

        # Create a mask to keep all other elements (those without 'precipitation')
        mask = np.ones(len(variable_array), dtype=bool)  # Start with all True
        num_variables = len(mask)

        mask[precipitation_indices] = False  # Set to False where 'precipitation' was found
        # Filter out the 'precipitation' elements
        data_all = data_all[mask]
        
    if activate_PCA:
        
        variables = data_all['Variable'].unique()

        if use_standardize_centrered:
            data_matrix = np.array([data_all[data_all['Variable'] == var]['data_norm_centree'].values[0] for var in variables]).T
        else:
            data_matrix = np.array([data_all[data_all['Variable'] == var]['data_norm'].values[0] for var in variables]).T

        # data_matrix shape (10957,15) for 15 variables
        pca = PCA(n_components=PCA_component)
        pca_data = pca.fit_transform(data_matrix)  # PCA-transformed data
        
        # Normalize PCA-transformed data between 0 and 1
        # scaler = MinMaxScaler()
        # pca_data_normalized = scaler.fit_transform(pca_data)
        # pca_data_normalized = np.array(pca_data_normalized).T
  
        #Esnure that the min and max values are 0 and 1 respectively
        pca_data_normalized = (pca_data - np.min(pca_data)) / (np.max(pca_data) - np.min(pca_data))
        pca_data_normalized = np.array(pca_data_normalized).T   
        print(np.max(pca_data_normalized),np.min(pca_data_normalized))
        
    else:
        
        pca_data_normalized = None 
    
    lhs_sample, lhs_sample_scale, event = _lhsmaximin(input_path, out_path_sample, data_all, num_variables, num_intervals, limit_to_points, lat, lon, increment_stdv, increment_maximin, 
                                                      keep, period, activate_PCA, PCA_component, pca_data_normalized, use_standardize_centrered)
    
    if activate_PCA:
        dir_name = f'{out_path_figure}{num_intervals} classes and {PCA_component} PCA'

    else:
        dir_name = f'{out_path_figure}{num_intervals} classes and {num_variables} var'
    
    create_directory(dir_name)

    # Define the file name
    file_name = f"{dir_name}/TR_lhs_orig.txt"
    TR_list, KS_list, non_u_list, empty_sub_intervals_list, diff_below_25_list, diff_above_75_list = [], [], [], [], [], []
    
    # plotlhs(num_variables, num_intervals, data_all, lhs_sample, lhs_sample_scale, option, save_fig = out_path_figure)
    month_hist(event, num_variables, num_intervals, save_fig= dir_name)
    plot_pdf(num_variables,  data_all, lhs_sample, lhs_sample_scale, event, option, save_fig = dir_name)
    
    # Open the file in write mode and write the output to it
    with open(file_name, 'a') as file:
        for var in range(num_variables):
            var_name = data_all['Variable'][var]
            
            file.write(f'---------{var_name}---------\n')

            # diff = (np.std(lhs_sample[:, var]) - np.std(data_all['data_norm'][var])) * 100 / np.std(data_all['data_norm'][var])
            # line = f"{var_name}: {diff}\n"  # Create a string with the variable name and difference
            KS_statistic, p_value = stats.kstest(lhs_sample[:,var], 'uniform')
            line = f"KS: {KS_statistic}\n"  # Create a string with the variable name and difference
            KS_list.append(KS_statistic)
            file.write(line)  # Write the string to the file
            
            diff = (np.max(lhs_sample[:,var])-np.min(lhs_sample[:,var]))/(np.max(data_all['data_norm'][var])-np.min(data_all['data_norm'][var]))*100
            TR_list.append(diff)
            line = f"TR: {diff}\n"
            file.write(line)  # Write the string to the file
            
            # Calculate recovery rate for values below the 25th percentile and above the 75th percentile
            percentile_25 = np.percentile(data_all['data_norm'][var], 25)
            percentile_75 = np.percentile(data_all['data_norm'][var], 75)

            if percentile_25 != float(0):
                # Calculate diff for values below the 25th percentile and above the 75th percentile
                diff_below_25 = (np.max(lhs_sample[lhs_sample[:, var] < percentile_25, var]) - np.min(lhs_sample[lhs_sample[:, var] < percentile_25, var])) / (percentile_25 - np.min(data_all['data_norm'][var])) * 100
            else:
                diff_below_25 = np.nan
            
            diff_below_25_list.append(diff_below_25)
            diff_above_75 = (np.max(lhs_sample[lhs_sample[:, var] > percentile_75, var]) - np.min(lhs_sample[lhs_sample[:, var] > percentile_75, var])) / (np.max(data_all['data_norm'][var]) - percentile_75) * 100
            diff_above_75_list.append(diff_above_75)

            line = f"TR below 25th percentile: {diff_below_25}\n"
            file.write(line)  # Write the string to the file
            line = f"TR above 75th percentile: {diff_above_75}\n"
            file.write(line)  # Write the string to the file

            file.write('\n')
            
    print(f"Output saved to {file_name}")
    
    #==-----------===[|Check number of points for each hyperbox|]===---------------==
    # !! Not mandatory to get Samples, it's just to see if sample are alone on their own intervals !! #
    file_name = f"{dir_name}/Non-unicity_stat.txt"

    # intervals = [[i / num_intervals, (i + 1) / num_intervals] for i in range(num_intervals)]
    intervals = [[i / 100, (i + 1) / 100] for i in range(100)]

    actual_inter = []
    density = []
    with open(file_name, 'w') as file:
        for var in range(num_variables):
            var_name = data_all['Variable'][var]
            counts = np.zeros(len(intervals))  # Initialize counts for each interval
            for i in range(len(lhs_sample)):
                value = lhs_sample[i, var]  # Get the value from sobol_sample
                for j, interval in enumerate(intervals):
                    if interval[0] <= value <= interval[1]:
                        counts[j] += 1

            # Finding counts greater than 2
            counts_greater_than_1 = counts[counts > 1]
            # Calculating percentage
            # percentage_counts_greater_than_1 = (np.sum(counts_greater_than_1)/ num_intervals) * 100
            percentage_counts_greater_than_1 = (np.sum(counts_greater_than_1)/ 100) * 100

            non_u_list.append(percentage_counts_greater_than_1)
            line = f"{var_name} NonUnicity: {percentage_counts_greater_than_1}\n"  # Create a string with the variable name and difference
            file.write(line)  # Write the string to the file

            density.append(percentage_counts_greater_than_1)
            
            # Count empty intervals
            # empty_intervals_count = (np.sum(counts == 0)/num_intervals)*100
            empty_intervals_count = (np.sum(counts == 0)/100)*100

            line = f"{var_name} Emptyintervals: {empty_intervals_count}\n"  # Create a string with the variable name and difference
            file.write(line)  # Write the string to the file
            empty_sub_intervals_list.append(empty_intervals_count)

    plot_non_Uni(density, dir_name, data_all, num_intervals)
    
    # Define the file name
    file_name = f"{dir_name}/mean_stat.txt"
        
    with open(file_name, 'w') as file:
        
        
        line = f"Mean TR: {np.mean(TR_list)}\n"
        file.write(line)
        line = f"Max TR: {np.nanmax(TR_list)}\n"
        file.write(line)
        line = f"Min TR: {np.nanmin(TR_list)}\n"
        file.write(line)
        
        file.write("\n")
        
        line = f"Mean KS: {np.mean(KS_list)}\n"
        file.write(line)
        line = f"Max KS: {np.nanmax(KS_list)}\n"
        file.write(line) 
        line = f"Min KS: {np.nanmin(KS_list)}\n"
        file.write(line) 
        
        file.write("\n")

        line = f"Mean Non-unicity: {np.mean(non_u_list)}\n"
        file.write(line) 
        
        line = f"Empty sub-intervals: {np.mean(empty_sub_intervals_list)}\n"
        file.write(line)
        
        file.write("\n")
        
        line = f"Mean TR below 25th percentile: {np.nanmean(diff_below_25_list)}\n"
        file.write(line)
        line = f"Max TR below 25th percentile: {np.nanmax(diff_below_25_list)}\n"
        file.write(line)
        line = f"Min TR below 25th percentile: {np.nanmin(diff_below_25_list)}\n"
        file.write(line)

        file.write("\n")
        
        line = f"Mean TR above 75th percentile: {np.mean(diff_above_75_list)}\n"
        file.write(line)
        line = f"Max TR above 75th percentile: {np.nanmax(diff_above_75_list)}\n"
        file.write(line)
        line = f"Min TR above 75th percentile: {np.nanmin(diff_above_75_list)}\n"
        file.write(line)

    print(f"Output mean/max/min stat saved to {file_name}")

    return data_all, lhs_sample, lhs_sample_scale, event

#----------------------/MAIN/---------------------------#

#==---------------------------===[|Option|]===-------------------------==#
root = "C:/Users/MV276930/Desktop/THESE"

# Boolean indicating whether to remove empty hyperboxes from the dataset.
remove = True
keep = True
option = None

#__________Site and path to use_______________
site = 'cad' #ex : ['wrf', 'cad', 'gre']
# out_path_figure =  f"{root}/PYTHON/FIGURES/All_analysis_version_OK_opt_TR_samplebysample/Test/"
# out_path_sample = f"{root}/PYTHON/SAMPLES/All_analysis_version_OK_opt_TR_samplebysample/Test/"
out_path_figure =  f"{root}/PYTHON/FIGURES/All_analysis_version_OK_opt_TR_allinone/CNN_Train_val_samples/"
out_path_sample = f"{root}/PYTHON/SAMPLES/All_analysis_version_OK_opt_TR_allinone/CNN_Train_val_samples/"

input_path_Cad = f"D:/DATASET/ERA5/1986-2023_Cadarache/"
input_path_Gre = f"D:/DATASET/MAR-MPI_LHS/EUv_SSP2/"

#________LHS option_________
num_variables = 15 # Number of variables!
num_intervals = 300 # Number of intervals, or classes!
limit_to_points = 100 # A configuration can gives 100 +/- 4 points, so we specifiy 100 points exactly
# limit to point is no MORE USED !
#__________PCA and Kmeans parameters__________
activate_PCA = True # Apply PCA ?
use_standardize_centrered = True
PCA_component = 4 # Number of PCA components !

#__________Increment for optimization__________
# Increment for searching best configuration.
increment_stdv = 1
increment_maximin = 1

if 'cad' in site.lower():
    #----CAD----
    lon = 5.767
    lat = 43.680
    # period = ('2021-01-01', '2022-04-01')
    period = ('1993', '2022')
    input_path = input_path_Cad
    #__________Data generation parameters_________
    calculate_daily_tmax_min = True # If you want to calculate daily temperature max and min.
    calculate_daily_rain_max=True # If you want to calculate daily rain max.
    calculate_daily_rain_cumu=True # If you want to calculate daily rain cumulated.
    agregate_daily = True # If you want to get daily data by resampling.
    calculation_gradient_pressure_level_used = 925 # Pressure level used for the calculation of the gradient. hPa
    out_path_figure =  f"{out_path_figure}Cadarache_Run/"
    out_path_sample = f"{out_path_sample}Cadarache_Run/"
    num_variables = 15 # Number of variables!

elif 'gre' in site.lower():
    #----GRE----
    lon = 5.727 # Coordinate of Grenoble for MAR
    lat = 45.193
    period = ('2036', '2065')
    input_path = input_path_Gre
    #__________Data generation parameters_________
    calculate_daily_tmax_min = False # If you want to calculate daily temperature max and min.
    calculate_daily_rain_max=False # If you want to calculate daily rain max.
    calculate_daily_rain_cumu=False # If you want to calculate daily rain cumulated.
    agregate_daily = False # If you want to get daily data by resampling.
    calculation_gradient_pressure_level_used = 925 # Pressure level used for the calculation of the gradient. hPa
    out_path_figure =  f"{out_path_figure}Grenoble_Run/"
    out_path_sample = f"{out_path_sample}Grenoble_Run/"
    # out_path_figure =  f"{out_path_figure}Test/"
    # out_path_sample = f"{out_path_sample}Test/"
    num_variables = 14 # Number of variables!

if activate_PCA:
    create_directory(f'{out_path_figure}PCA_lhs_orig_histo_{period}')
    out_path_figure = f'{out_path_figure}PCA_lhs_orig_histo_{period}/'
else:
    create_directory(f'{out_path_figure}lhs_orig_histo_{period}')
    out_path_figure = f'{out_path_figure}lhs_orig_histo_{period}/'

# Run Latin Hypercube Sampling (LHS) with specified parameters.
data_all, lhs_sample, lhs_sample_scale, event = run_lhs(num_variables, num_intervals, limit_to_points, option, site, lon, lat, input_path, out_path_figure, out_path_sample,
                                                         keep=keep, remove=remove, increment_stdv=increment_stdv, increment_maximin=increment_maximin, period=period,
                                                         calculate_daily_rain_cumu=calculate_daily_rain_cumu, calculate_daily_rain_max=calculate_daily_rain_max, 
                                                         calculate_daily_tmax_min=calculate_daily_tmax_min, agregate_daily=agregate_daily, calculation_gradient_pressure_level_used=calculation_gradient_pressure_level_used,
                                                         activate_PCA=activate_PCA, PCA_component=PCA_component, use_standardize_centrered=use_standardize_centrered)

