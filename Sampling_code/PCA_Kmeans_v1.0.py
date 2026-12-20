#%%
import matplotlib.pyplot as plt
import os
import sys
import random
import shutil
import pickle
from datetime import datetime
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib as mpl
mpl.rcParams['savefig.bbox'] = 'tight'
from sklearn.cluster import KMeans
from scipy import stats
from sklearn.decomposition import PCA

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../Sampling_code_working/Utils')))
import open_data

from IPython import get_ipython
get_ipython().run_line_magic('matplotlib', 'qt5')

#--------------------/PLOT_STUFF/-----------------------
    
def plot_pdf(num_variables, num_clusters, data_all, k_sample_scale, save_fig):

    data = data_all['data']
    # Plot the scatter plot of lhs_sample
    for var in range(num_variables):
        
        fig, ax = plt.subplots()
        var_name = data_all['name'][var]

        # Plot PDF for File 1
        sns.histplot(data[var], kde=False, color='blue',stat="probability", ax=ax, alpha=0.5, bins=40)
        for i in range(len(k_sample_scale)):
            ax.scatter(k_sample_scale[i][var], 0.0001, color='red', marker='o', s=70)
        
        # for i in range(100):
        #     for j in range(100):
        #         ax.add_patch(plt.Rectangle((i / self.num_intervals, j / self.num_intervals),
        #                                 1 / self.num_intervals, 1 / self.num_intervals,
        #                                 fill=None, edgecolor='black'))
                
        # ax.set_title(f"PDF - {var_name}", fontsize=14)
        ax.set_xlabel(f"{var_name}",fontsize=14)
        ax.set_ylabel("Density",fontsize=14)
        if 'precipitations' in str(data_all['Variable'][var]):
            ax.set_ylim(0, 0.8)
        if 'Rain' in str(data_all['Variable'][var]):
            ax.set_ylim(0, 0.8)

        # increase label of ticks :
        ax.xaxis.set_tick_params(labelsize=14)
        ax.yaxis.set_tick_params(labelsize=14)

        plt.savefig(f'{save_fig}/hist of {var_name}.png')  # You can use different file formats such as .png, .jpg, .pdf, etc.

    plt.close('all')

def plotlhs(num_variables, data_all, k_sample, k_sample_scale, save_fig):

    """
    Generate a plot to visualize, how the point are in space.
    """

    # Plot the grid containing intervals
    data = data_all['data']
    made = []

    for var1 in range(num_variables):
        for var2 in range(num_variables):

            data1 = data_all['data'][var1]           
            data2 = data_all['data'][var2]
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
                    # Plot the scatter plot of lhs_sample
                    for i in range(len(k_sample_scale)):
                        ax.scatter(k_sample_scale[i][var1], k_sample_scale[i][var2], color='red', marker='o')

                    m, b = np.polyfit(np.array(data1), np.array(data2), 1)
                    regression_line_y = m * data1 + b
                    regression_line, = ax.plot(data1, regression_line_y, label="Regression Line", color='red')

                    # Calculate correlation coefficient
                    correlation_coefficient = np.corrcoef(np.array(data1), np.array(data2))[0, 1]

                    # Display correlation coefficient in the label
                    corr_label_text = f"Correlation: {correlation_coefficient:.4f}"
                    
                    var_1, var_2 = data_all['name'][var1], data_all['name'][var2]

                    ax.set_xlabel(f'{var_1}')
                    ax.set_ylabel(f'{var_2}')
                    # ax.set_title(f"Scatter and Regression Plot: {var1} vs {var2}")
                    ax.legend()
                    ax.grid(True)
                    ax.text(np.min(data1), np.mean(data2), f'R = {correlation_coefficient:.4f}', fontsize=12, color='red')

                    print(f'saving file for {var_1} and {var_2}')
                    plt.savefig(f'{save_fig} {var_1} and {var_2}.png')  # Change the file extension as needed
                    
                    plt.close()
                    made.append([var1,var2])
                        
        # plt.close('all')

def month_hist(event, num_clusters, save_fig):

    # Convert the "event" array to a pandas DataFrame
    df = pd.DataFrame({'event': event[:,0].ravel()})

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
    plt.savefig(f'{save_fig}/month_hist.png')  # You can use different file formats such as .png, .jpg, .pdf, etc.

#--------------------/UTILS/-----------------------------

def save_data_all(data_all, file_path):
    with open(file_path, 'wb') as f:
        pickle.dump(data_all, f)

def load_data_all(file_path):
    with open(file_path, 'rb') as f:
        data_all = pickle.load(f)
    return data_all

def get_output_path_figure(out_path_figure, period, activate_PCA):
    if activate_PCA:
        return f'{out_path_figure}PCA_kmeans_histo_{period}/'
    else:
        return f'{out_path_figure}kmeans_histo_{period}/'
    
def get_output_path_sample(out_path_sample, num_variables, pr_clusters, pr_PCA_component, activate_PCA):
    if activate_PCA:
        
        return f'{out_path_sample}PCA_kmeans_sample_{num_variables}_{pr_clusters}_{pr_PCA_component}_SEED.npy'

    else:
        return f'{out_path_sample}kmeans_sample_{num_variables}_{pr_clusters}_SEED.npy'

def backupfiles(file_path, ID):
    # Déplacer chaque fichier s'il existe
    if os.path.exists(file_path):
        # Générer un dossier de sauvegarde unique
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        new_dir = f"{out_path_sample}bckp_{ID}_{current_time}"
        
        # Créer le répertoire de sauvegarde
        os.makedirs(new_dir, exist_ok=True)
        new_file_path = os.path.join(new_dir, os.path.basename(file_path))
        shutil.move(file_path, new_file_path)
        print(f"Fichier déplacé dans : {new_file_path}")
    else:
        print(f"Le fichier {file_path} n'existe pas")

def save_sample(keep, out_path_sample, best_seed, activate_PCA):
        
    if keep == True:
        out_path_sample = os.path.dirname(out_path_sample) + '/'
        
    file_path = get_output_path_sample(out_path_sample, num_variables, num_clusters, 
                                        PCA_component, activate_PCA)
    
    if activate_PCA:
        ID_name = "PCA_kmeans"
        backupfiles(file_path, ID_name)
        np.save(f'{out_path_sample}PCA_kmeans_sample_{num_variables}_{num_clusters}_{PCA_component}_SEED.npy', best_seed)
    else:
        ID_name = "kmeans"
        backupfiles(file_path, ID_name)
        np.save(f'{out_path_sample}kmeans_sample_{num_variables}_{num_clusters}_SEED.npy', best_seed)    
        
    return ID_name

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

def is_array_present(array, array_list):
    """
    Check if the array is already present in the list of arrays.
    """
    for existing_array in array_list:
        if np.array_equal(array, existing_array):
            return True
    return False

def star_discrepancy(k_sample):
    # Number of points in the sample
    n = len(k_sample)
    
    # Number of dimensions
    d = k_sample.shape[1]
    
    # Calculate the discrepancy for each dimension
    discrepancies = []
    for dim in range(d):
        sorted_indices = np.argsort(k_sample[:, dim])
        sorted_sample = k_sample[sorted_indices]
        discrepancies.append(max((i+1)/n - sorted_sample[i, dim] for i in range(n)))
    
    # Return the maximum discrepancy across all dimensions
    return np.mean(discrepancies)

def nearest_points(array_1, array_2, opt_closest, opt_repetition):

    """
    Search nearest point from array_2 in array_1 and save
    the index corresponding of array_1
    
    """
    
    # Array_1 must be bigger than array_2
    print('Array_1', np.shape(array_1)) # Ex : (1500, 15) 
    print('Array_2', np.shape(array_2)) # Ex : (100, 15) or same size
    closest_point = []

    if opt_closest == 'allinone' and not opt_repetition:
        
        print(f'nearest_point determine with allinone method with repetition : {opt_repetition}')
        
        if np.shape(array_1)[0] > np.shape(array_2)[0]: 
            # Calculate all pairwise distances
            # shape (size array_1, size array_2)
            distances_table_samples= np.linalg.norm(array_1[:, np.newaxis] - array_2, axis=2)

            List_of_closest_points = []
            
            while np.shape(List_of_closest_points)[0]<np.shape(array_2)[0]:
                
                closest_pt = np.where(distances_table_samples== np.min(distances_table_samples))

                # if not opt_repetition:
                distances_table_samples[:, closest_pt[1][0]] = np.inf
                distances_table_samples[closest_pt[0][0]] = np.inf
                # else:
                    # distances_table_samples[:, closest_pt[1][0]] = np.inf

                # closest_point.append(int(closest_pt[0][0]))
                
                List_of_closest_points.append([closest_pt[1][0], closest_pt[0][0]])
                    
            List_of_closest_points_sorted = sorted(List_of_closest_points, key=lambda x: x[0])

            for closest_pt in List_of_closest_points_sorted:

                closest_point.append(int(closest_pt[1])) # Must be index of array_1
    
    elif opt_closest == 'samplebysample' or (opt_closest=='allinone' and opt_repetition):
        
        print(f'nearest_point determine with samplebysample method with repetition : {opt_repetition}')
        
        if np.shape(array_1)[0] > np.shape(array_2)[0]: 

            distances_table_samples= np.linalg.norm(array_1[:, np.newaxis] - array_2, axis=2)

            for c in range(len(array_2)): # Iterate sequentially sample by sample
                mini_distance = np.argmin(distances_table_samples[:,c])
                if not opt_repetition:
                    distances_table_samples[mini_distance,:] = np.inf
                #to not take same point accidentally !
                closest_point.append(mini_distance)
                        
    return closest_point

#----------------------/Clustering/---------------------

def kmeans(data_all, num_variables, num_clusters, activate_PCA, PCA_component, seed, opt_repetition, Closest_pt_method, keep):

    # Prepare the data for clustering
    k_sample, k_sample_centree, k_sample_scale, k_time = [], [], [], []
    for var in range(num_variables):
        k_sample.append(data_all['data_norm'][var])
        k_sample_scale.append(data_all['data'][var])
        k_sample_centree.append(data_all['data_norm_centree'][var])
        k_time.append(data_all['time'][var])

    k_sample, k_sample_centree, k_sample_scale, k_time = np.array(k_sample).T, np.array(k_sample_centree).T, np.array(k_sample_scale).T, np.array(k_time).T
    
    if activate_PCA:
        # Apply PCA to reduce dimensionality
        pca = PCA(n_components=min(num_variables, PCA_component))  # Reduce to 5 components or less based on num_variables
        k_sample_pca = pca.fit_transform(k_sample_centree)  # Transform the data using PCA
    
        # Application de K-means
        kmeans = KMeans(n_clusters=num_clusters, random_state=seed, n_init=100)
        kmeans.fit(k_sample_pca)  # Fit KMeans on PCA-reduced data

        # Choix d'un représentant par cluster
        cluster_centers = kmeans.cluster_centers_
        labels = kmeans.labels_
        
        closest_point = nearest_points(k_sample_pca, cluster_centers, Closest_pt_method, opt_repetition)
        
        # # Calculate distances to cluster centers
        # all_all_distances = []
        # for s in range(len(k_sample_pca)):
        #     all_distances = []
        #     for c in range(num_clusters):
        #         distances = np.mean(abs(k_sample_pca[s, :] - cluster_centers[c, :]))
        #         all_distances.append(distances)
        #     all_all_distances.append(all_distances)

        # # Find the closest point to each cluster center
        # closest_point = []
        # for c in range(num_clusters):
        #     closest_point.append(np.argmin(np.array(all_all_distances)[:, c]))
        
    else:
        # Application de K-means
        kmeans = KMeans(n_clusters=num_clusters, random_state=seed, n_init=100)
        kmeans.fit(k_sample)

        # Choix d'un représentant par cluster
        cluster_centers = kmeans.cluster_centers_
        labels = kmeans.labels_
        
        closest_point = nearest_points(k_sample, cluster_centers, Closest_pt_method, opt_repetition)
    
    k_sample = k_sample[np.array(closest_point)]
    k_sample_scale = k_sample_scale[np.array(closest_point)]
    event = k_time[np.array(closest_point)]

    return k_sample, k_sample_scale, event

def run_kmeans(num_clusters, num_variables, activate_PCA, PCA_component, site, pickle_file_path, lon, lat, input_path, out_path_figure, out_path_sample, seed, keep, period=None, opti_metrics='TR', increment = 1, 
               opt_repetition=False ,Closest_pt_method='allinone', calculate_daily_rain_cumu=True, calculate_daily_rain_max=True, 
               calculate_daily_tmax_min=True, agregate_daily=True, calculation_gradient_pressure_level_used=925):
    
    # Check if the CSV file already exists
    if os.path.exists(pickle_file_path):
        data_all = load_data_all(pickle_file_path)
        print(f"Data loaded from {pickle_file_path}")
    else:
        data_all = open_data.open_data(input_path, site, lon, lat, period, agregate_daily, 
                calculate_daily_tmax_min, calculate_daily_rain_max, calculate_daily_rain_cumu, 
                calculation_gradient_pressure_level_used).open_data()
    
        save_data_all(data_all, pickle_file_path)
        
    print('Totaling time:',len(data_all['time'][0]))
    
    res_min = np.inf
    stdv_max = -np.inf
    p_min = -np.inf
    ks_min = np.inf
    select = None
    for opt in range(increment):
        diff = 0
        print(TextColor.CYAN + TextColor.BOLD + f'***** Optimization sampling, increment : {opt} *****' + TextColor.RESET)
        
        if keep:
            if os.path.exists(out_path_sample):
                seed = int(np.load(out_path_sample))
                print(f"File with SEED found: {seed}")

        # elif seed is None:
        #     seed = random.uniform(0, 4294967295)  # Generate a floating-point number
        #     seed = int(abs(seed))  # Convert to a non-negative integer
        #     print('seed actual:',seed)
        if seed is None or select == 'auto':
            seed = random.uniform(0, 4294967295)  # Generate a floating-point number between 0 and 10 billion
            seed = int(abs(seed))  # Convert to a non-negative integer
            print('seed actual:',seed)
            select = 'auto'
        else:
            select == 'manual'
                

        k_sample, k_sample_scale, event = kmeans(data_all, num_variables, num_clusters, activate_PCA, PCA_component, seed, 
                                                 opt_repetition, Closest_pt_method, keep)

        # discrepancy_min = star_discrepancy(k_sample)

        # if discrepancy_min < res_min:

        #     best_seed = seeds[opt]
        #     res_min = discrepancy_min
        #     save_k_sample = k_sample
        #     save_k_sample_scale = k_sample_scale
        #     print(f'Discrepancy :  {res_min}')

        if opti_metrics.lower() == 'tr':
            diff = np.zeros((num_variables))
            # !!  If the "increment_stdv" increment is used, below it, only the samples will be retrieved  !! #
            # !!  that maximises the smallest value obtained for the overlap rate among the 13 variables.  !! #

            for var in range(num_variables):
                diff[var] = (np.max(np.array(k_sample)[:,var])-np.min(np.array(k_sample)[:,var]))/(np.max(data_all['data_norm'][var])-np.min(data_all['data_norm'][var]))*100
                
            if np.min(diff) > stdv_max:
                
                stdv_max = np.min(diff)
                best_seed = seed
                save_k_sample = np.array(k_sample)
                save_k_sample_scale = np.array(k_sample_scale)
                best_event = np.array(event)
                
                print(f'Recouvrement min :  {stdv_max}')
                print("Random Seed Value:", best_seed)
                
        elif opti_metrics.lower() == 'ks_mean':
            KS_statistic, p_value = np.zeros((num_variables)), np.zeros((num_variables))
            for var in range(num_variables):

                KS_statistic[var], p_value[var] = stats.kstest(np.array(k_sample)[:,var], 'uniform')

            if np.mean(KS_statistic) < ks_min:

                ks_min = np.mean(KS_statistic)
                best_seed = seed
                save_k_sample = np.array(k_sample)
                save_k_sample_scale = np.array(k_sample_scale)
                best_event = np.array(event)

                print(f'ks_value mean :  {ks_min}')
                print("Random Seed Value:", best_seed)
            
        elif opti_metrics.lower() == 'ks_minmax':
            KS_statistic, p_value = np.zeros((num_variables)), np.zeros((num_variables))
            for var in range(num_variables):

                KS_statistic[var], p_value[var] = stats.kstest(np.array(k_sample)[:,var], 'uniform')

            if np.max(KS_statistic) < ks_min:

                ks_min = np.max(KS_statistic)
                best_seed = seed
                save_k_sample = np.array(k_sample)
                save_k_sample_scale = np.array(k_sample_scale)
                best_event = np.array(event)
                print(f'ks_value minmax :  {ks_min}')
                print("Random Seed Value:", best_seed)

        elif opti_metrics.lower() == 'nonu':
            
            percentage_counts_greater_than_1 = []
            intervals = [[i / num_clusters, (i + 1) / num_clusters] for i in range(num_clusters)]
            
            for var in range(num_variables):
                var_name = data_all['Variable'][var]
                counts = np.zeros(len(intervals))  # Initialize counts for each interval
                for i in range(len(k_sample)):
                    value = k_sample[i, var]  # Get the value from sobol_sample
                    for j, interval in enumerate(intervals):
                        if interval[0] <= value <= interval[1]:
                            counts[j] += 1

                # Finding counts greater than 2
                counts_greater_than_1 = counts[counts > 1]
                # Calculating percentage
                percentage_counts_greater_than_1.append((np.sum(counts_greater_than_1)/ num_clusters) * 100)
            
            percentage_counts_greater_than_1 = np.array(percentage_counts_greater_than_1)
            if np.max(percentage_counts_greater_than_1) < nonu_min:

                nonu_min = np.max(percentage_counts_greater_than_1)
                best_seed = seed
                save_k_sample = np.array(k_sample)
                save_k_sample_scale = np.array(k_sample_scale)
                best_event = np.array(event)
                print(f'Non-unicity min :  {nonu_min}')
                print("Random Seed Value:", best_seed)
        
        else:
            raise ValueError("Invalid option for opti_metrics. Choose 'tr', 'ks_mean', 'ks_minmax' or 'nonu'.")
    
    save_sample(keep, out_path_sample, best_seed, activate_PCA)
    
    k_sample = save_k_sample
    k_sample_scale = save_k_sample_scale
    
    if activate_PCA:
        dir_name = f'{out_path_figure}{PCA_component} PCA, {num_clusters} clusters and {num_variables} var'
    else:
        dir_name=f'{out_path_figure}{num_clusters} clusters and {num_variables} var'

    create_directory(dir_name)

    # Define the file name
    file_name = f"{dir_name}/TR_KS_stat.txt"
    TR_list, KS_list, non_u_list, empty_sub_intervals_list, diff_below_25_list, diff_above_75_list = [], [], [], [], [], []
    # Open the file in write mode and write the output to it
    with open(file_name, 'w') as file:
        for var in range(num_variables):
            var_name = data_all['Variable'][var]
            
            file.write(f'---------{var_name}---------\n')

            # diff = (np.std(k_sample[:, var]) - np.std(data_all['data_norm'][var])) * 100 / np.std(data_all['data_norm'][var])
            # line = f"{var_name}: {diff}\n"  # Create a string with the variable name and difference
            KS_statistic, p_value = stats.kstest(k_sample[:,var], 'uniform')
            line = f"KS: '{KS_statistic}\n"
            KS_list.append(KS_statistic)
            file.write(line)  # Write the string to the file
            
            diff = (np.max(np.array(k_sample)[:,var])-np.min(np.array(k_sample)[:,var]))/(np.max(data_all['data_norm'][var])-np.min(data_all['data_norm'][var]))*100
            TR_list.append(diff)
            line = f"TR: {diff}\n"
            file.write(line)  # Write the string to the file
            
             # Calculate recovery rate for values below the 25th percentile and above the 75th percentile
            percentile_25 = np.percentile(data_all['data_norm'][var], 25)
            percentile_75 = np.percentile(data_all['data_norm'][var], 75)

            if percentile_25 != float(0):
                # Calculate diff for values below the 25th percentile and above the 75th percentile
                diff_below_25 = (np.max(k_sample[k_sample[:, var] < percentile_25, var]) - np.min(k_sample[k_sample[:, var] < percentile_25, var])) / (percentile_25 - np.min(data_all['data_norm'][var])) * 100
            else:
                diff_below_25 = np.nan
            
            diff_below_25_list.append(diff_below_25)
            diff_above_75 = (np.max(k_sample[k_sample[:, var] > percentile_75, var]) - np.min(k_sample[k_sample[:, var] > percentile_75, var])) / (np.max(data_all['data_norm'][var]) - percentile_75) * 100
            diff_above_75_list.append(diff_above_75)

            line = f"TR below 25th percentile: {diff_below_25}\n"
            file.write(line)  # Write the string to the file
            line = f"TR above 75th percentile: {diff_above_75}\n"
            file.write(line)  # Write the string to the file

            file.write('\n')


    print(f"Output saved to {file_name}")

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
    
    # plotlhs(num_variables,data_all, k_sample, k_sample_scale, save_fig = 'C:/Users/MV276930/Desktop/THESE/Python/cluster/')
    plot_pdf(num_variables, num_clusters, data_all, k_sample_scale, save_fig = dir_name)
    month_hist(best_event, num_clusters, save_fig= dir_name)

    print(TextColor.GREEN + TextColor.BOLD + '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
    print('!!!!!!!!! Succesfully sample data !!!!!!!!')
    print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!' + TextColor.RESET)

    return data_all, k_sample, k_sample_scale, event, best_seed

#----------------------/MAIN/---------------------------#

#==---------------------------===[|Option|]===-------------------------==#
root = "C:/Users/MV276930/Desktop/THESE"
keep = False

#__________Site and path to use_______________
site = 'cad' #ex : ['wrf', 'cad', 'gre']
# out_path_figure =  f"{root}/PYTHON/FIGURES/All_analysis_version_OK_opt_TR_allinone/CNN_Train_val_samples/"
# out_path_sample = f"{root}/PYTHON/SAMPLES/All_analysis_version_OK_opt_TR_allinone/CNN_Train_val_samples/"

out_path_figure =  f"{root}/PYTHON/FIGURES/All_analysis_version_OK_opt_TR_allinone/Test/"
out_path_sample = f"{root}/PYTHON/SAMPLES/All_analysis_version_OK_opt_TR_allinone/Test/"

input_path_Cad = f"D:/DATASET/ERA5/1986-2023_Cadarache/"
input_path_Gre = f"D:/DATASET/MAR-MPI_LHS/EUv_SSP2/"

#________Kmeans option_________
activate_PCA = False
num_variables = 15 # Number of variables!
num_clusters = 100
PCA_component=2
seed= None

#________Closest_pt_finding option_________
# Closest_pt_method = 'samplebysample' # option : 'samplebysample' or 'allinone'
Closest_pt_method = 'allinone'
opt_repetition=False

#__________Increment for optimization__________
# Increment for searching best configuration.
opti_metrics = 'TR' # option : 'TR', 'KS_mean', 'KS_minmax' or 'nonu'
increment= 100

pr_clusters = 100 # previous number of points (sample) used, from previous configuration.
pr_PCA_component = 2 # previous pca component.  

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

pickle_file_path = os.path.join(out_path_sample, f"data_all_{period}.pkl")

# for PCA_component in range(5,14,1):

    # out_path_figure =  f"{root}/PYTHON/FIGURES/All_analysis_version_OK_opt_TR_allinone/Cadarache_Run/"
    # out_path_sample = f"{root}/PYTHON/FIGURES/All_analysis_version_OK_opt_TR_allinone/Cadarache_Run/"
        
    
out_path_figure = get_output_path_figure(out_path_figure, period, activate_PCA)
create_directory(out_path_figure)

if keep:
    out_path_sample = get_output_path_sample(out_path_sample, num_variables, pr_clusters, pr_PCA_component, activate_PCA)

# Run Kmeans with specified parameters.
data_all, k_sample, k_sample_scale, event, best_seed = run_kmeans(num_clusters, num_variables, activate_PCA, PCA_component, site, pickle_file_path, lon, lat, input_path, 
                                                            out_path_figure, out_path_sample, seed, keep, period=period, opti_metrics=opti_metrics, increment=increment, opt_repetition=opt_repetition,
                                                            Closest_pt_method=Closest_pt_method, calculate_daily_rain_cumu=calculate_daily_rain_cumu, calculate_daily_rain_max=calculate_daily_rain_max, 
                                                            calculate_daily_tmax_min=calculate_daily_tmax_min, agregate_daily=agregate_daily, 
                                                            calculation_gradient_pressure_level_used=calculation_gradient_pressure_level_used)


# %%
