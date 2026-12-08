### this is a script for looking at how changing intensity thresholding before fitting affects the lifetime results
### also at how reduced photon counts affect lifetime results via decimation

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
from cycler import cycler
from tqdm import tqdm

from FlimeraData import FlimeraData, FlimeraCalibration, TCSPCImage, NoiseModel, FitParameters, Algorithm, LifetimeCalculator
from FlimeraData.Util.TCSPCImage import ROI, TCSPCImage
from scipy.ndimage import median_filter
from tqdm import tqdm
from matplotlib.collections import PolyCollection

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 12,
    "ytick.labelsize": 12,
    "xtick.labelsize": 12,
    "axes.grid": True,
    "figure.figsize": (6,4),
    "grid.alpha": 0.3,
    "axes.prop_cycle": cycler(color=['#377eb8', '#ff7f00', '#4daf4a',
                  '#f781bf', '#a65628', '#984ea3',
                  '#999999', '#e41a1c', '#dede00']),
    "lines.markersize": 2
})


def decimate_data(data: FlimeraData, calibration_data: FlimeraCalibration, lifetime_calculator: LifetimeCalculator, title:str,
                  decimation_factor: int = 1, calibrate: bool = True, output: bool = True) -> TCSPCImage:
    """
    decimates the data by a factor of decimation_factor
    Params
    :param data: FlimeraData dataset
    :param calibration_data: FlimeraCalibration dataset
    :param lifetime_calculator: LifetimeCalculator instance
    :param decimation_factor: factor to decimate the data by
    :param calibrate: whether to use calibration data
    :param output: whether to output the results
    :param title: title for the output plots
    Output
    :return: Decimated FlimeraData dataset
    """
    x_markers = data.x_positions.copy() 
    y_markers = data.y_positions.copy() 
    markers = data.markers.copy() # 2 = photon, 15 = not
    micro_times = data.micro_times.copy()  # bins

    photon_mask = (markers == 2) # bool array

    # select position markers of photon events
    x_positions = x_markers[photon_mask]
    y_positions = y_markers[photon_mask]

    raw_int = data.generate_intensity_image(remove_outliers=False)
    hot_pixel_map = np.zeros_like(raw_int)
    hot_pixel_map[raw_int > median_filter(raw_int, size=3) * 1.5] = 1
    # where photon mask event has x and y matching a hot pixel from the map
    hot_photon_mask = np.zeros_like(markers, dtype=bool)
    hot_photon_mask[photon_mask] = (hot_pixel_map[y_positions, x_positions] == 1)
    # set the markers of those hot pixel events to 3 
    markers[hot_photon_mask] = 3    
    remaining_photons = markers == 2

    # lets decimate this 
    decimation_mask = np.zeros_like(markers, dtype=bool)
    decimation_mask[remaining_photons] = (np.random.random(np.count_nonzero(remaining_photons))*100 < decimation_factor)
    markers[decimation_mask] = 4

    # create a mask of the photon events
    photon_mask = (markers == 2) # bool array

    # select position markers of photon events
    x_positions = x_markers[photon_mask]
    y_positions = y_markers[photon_mask]
    micro_times = micro_times[photon_mask]


    t_min = micro_times.min()
    micro_times -= t_min
    t_max = micro_times.max()
    num_bins = int(t_max) + 1
    lin = (y_positions * (dim_x * num_bins) + x_positions * num_bins + micro_times)

    # actually making the tcspc image
    tcspc_arr = np.bincount(lin, minlength=dim_x * dim_y * num_bins).reshape((dim_y, dim_x, num_bins))

    if calibrate:
        irf = calibration_data.irf
    else:
        irf = None
    # in a construct for fitting
    tcspc_imag = TCSPCImage(image=tcspc_arr, irf=irf,
                            t_bin_width=data.time_bin_width, pixel_height=data.pixel_height/data.magnification, 
                            pixel_width=data.pixel_width/data.magnification)
    tcspc_imag = tcspc_imag.bin_image(1, 1, 1)

    fit_start = np.median(np.argmax(tcspc_imag.image, axis=2)).astype(int) + 50
    fit_start = 200
    fit_end = num_bins - 10
    # fitting in flimj
    # again fit range should be automated somehow, this is from visual inspection
    fit_parameters = FitParameters(noise_model=NoiseModel.POISSON_DATA, algorithm=Algorithm.LMA, 
                                intensity_threshold_percent=99, lifetime_range=(0, 10e-9), 
                                fit_range=(fit_start, fit_end),num_lifetime_components=1)
    lifetime_imag = lifetime_calculator.calculate_lifetimes(tcspc_image=tcspc_imag, 
                                                            fit_parameters=fit_parameters)

    # lets have a look then
    if output:
        fig, ax = plt.subplots(1, 2)
        im = ax[0].imshow(lifetime_imag.average_lifetime_image*1e9, cmap='turbo', aspect=data.pixel_width/data.pixel_height)
        cb = plt.colorbar(im, ax=ax[0], location='right', fraction=0.065, pad=0,
                        label='mean lifetime (ns)')
        #ax[0].set_axis_off()
        ax[0].set_title(f'Mean Lifetime')

        im = ax[1].imshow(lifetime_imag.tcspc_image.intensity_image, cmap='gist_gray', aspect=data.pixel_width/data.pixel_height)
        cb = plt.colorbar(im, ax=ax[1], location='right', fraction=0.065, pad=0,
                        label='counts')
        #ax[1].set_axis_off()
        ax[1].set_title(f'Intensity')
        plt.suptitle(f'Data decimated by {decimation_factor}%')
        plt.tight_layout()
        plt.savefig(f"Scripts/20261202-figs/decimated_data_{title}.png", dpi=300, bbox_inches='tight')
        plt.close()
    return lifetime_imag, tcspc_imag



def plot_lifetime_range(data: TCSPCImage, lifetime_calculator: LifetimeCalculator, fit_start: int, fit_end: int, title: str) -> None:
    """
    Plot the mean and standard deviation of lifetimes as a function of the intensity threshold.
    """
    num_points = []
    mean_int = []
    lt_mean = []
    lt_std = []
    pc_range = np.arange(95, 100, 0.1)

    # looping over the range of percentiles of interest and fitting to them
    for idx, i in enumerate(tqdm(pc_range, desc='fitting')):
        intensity_data = data.intensity_image
        percentile = np.percentile(intensity_data, i)
        n_greater_than = intensity_data[intensity_data > percentile]
        num_points.append(len(n_greater_than))
        mean_int.append(np.mean(n_greater_than))
        fit_parameters = FitParameters(noise_model=NoiseModel.POISSON_DATA, algorithm=Algorithm.GLOBAL, 
                                intensity_threshold_percent=i, lifetime_range=(0., 8e-9),  
                                fit_range=(fit_start, fit_end),num_lifetime_components=1)
        # this does the fitting
        lifetime_image = lifetime_calculator.calculate_lifetimes(tcspc_image=data, fit_parameters=fit_parameters) 
        lifetimes = lifetime_image.t0_image.ravel() * 1e9
        lifetimes = lifetimes[lifetimes != 0]
        lt_mean.append(np.mean(lifetimes))
        lt_std.append(np.std(lifetimes))

    fig, ax = plt.subplots(1, 1, figsize=(6,4))

    x = np.asarray(pc_range, dtype=float)
    mean = np.asarray(lt_mean, dtype=float)
    std = np.asarray(lt_std, dtype=float)
    counts = np.asarray(num_points, dtype=float)

    lower, upper = mean - std, mean + std

    # this adds bands to indicate the SD and coloured by how many photons are present
    polygons = [[(x[i], lower[i]), (x[i + 1], lower[i + 1]), (x[i + 1], upper[i + 1]), (x[i], upper[i])] for i in range(len(x) - 1)]

    # colour of band is the average number of counts
    band = PolyCollection(polygons, array=(counts[:-1] + counts[1:]) / 2, cmap="viridis", edgecolors="none", alpha=0.9)
    ax.add_collection(band)
    ax.autoscale_view()

    ax.plot(x, mean, linestyle=" ", marker="o", color="black")
    cbar = fig.colorbar(band, ax=ax, label="Number of pixels")
    cbar.minorticks_on()
    ax.set_ylabel('Mean lifetime (ns)')
    ax.set_xlabel('Percentile')
    ax.set_title(f'Thresholding effects (decimation={title}%)')

    plt.savefig(f"Scripts/20261202-figs/lifetime_variation_{title}.png", dpi=300, bbox_inches='tight')
    plt.close()

    return np.mean(mean[0:3]), np.mean(mean[-3:-1]), np.mean(std[0:3]), np.mean(std[-3:-1])

# loading some data to look at
name = r'C:\Users\2653957M\OneDrive - University of Glasgow\Data\2026\26_11\20261112\20261112_beads_static_flim_1_10s'
calibration_data = FlimeraCalibration(file_path=r'C:\Users\2653957M\OneDrive - University of Glasgow\Data\2026\26_11\20261112_irf_1s.H5', magnification=40, log=False)
flimera_data = FlimeraData(file_path=f"{name}.H5", magnification=40, log=False, calibration=calibration_data)

# building a bridge
path_to_fiji_install = r"C:\Users\2653957M\Apps\Fiji"
lifetime_calculator = LifetimeCalculator(imagej_path=path_to_fiji_install, log=False)

dim_x = 192
dim_y = 127
width = 18.4 * 1e-6
height = 9.2 * 1e-6

mean_i_range = np.array([])
mean_f_range = np.array([])
std_i_range = np.array([])
std_f_range = np.array([])
max_i_range = np.array([])

decimation_range = np.arange(0, 100, 2)
max_counts = flimera_data.generate_intensity_image(remove_outliers=True).max()

# looping over a range of decimation values to produce a decimated image, fit to it,
# and then look at how the mean lifetime and SD change over intensity thresholding
for decimation_factor in tqdm(decimation_range,):
    decimated_lifetime_image, decimated_tcspc = decimate_data(flimera_data, calibration_data, lifetime_calculator, title=decimation_factor,
                                                            decimation_factor=decimation_factor, calibrate=True, output=True)

    mean_i, mean_f, std_i, std_f = plot_lifetime_range(decimated_tcspc, lifetime_calculator, fit_start=200, fit_end=1000, title=decimation_factor)
    mean_i_range = np.append(mean_i_range, mean_i)
    mean_f_range = np.append(mean_f_range, mean_f)
    std_i_range = np.append(std_i_range, std_i)
    std_f_range = np.append(std_f_range, std_f)
    max_i_range = np.append(max_i_range, np.max(decimated_tcspc.intensity_image))

fig, ax = plt.subplots(2, 2, figsize=(10,8))

# plot of final mean lifetimes
ax[0, 0].plot(max_i_range, mean_f_range, marker='o')
ax[0, 0].set_xlabel('Maximum counts after decimation')
ax[0, 0].set_ylabel('Mean lifetime (ns)')
ax[0, 0].set_title('Mean lifetime at high threshold')

# plot of final standard deviations
ax[0, 1].plot(max_i_range, std_f_range, marker='o')
ax[0, 1].set_xlabel('Maximum counts after decimation')
ax[0, 1].set_ylabel('Standard deviation (ns)')
ax[0, 1].set_title('Final SD at high threshold')

# plot of delta mean lifetimes
ax[1, 0].plot(max_i_range, mean_f_range-mean_i_range, marker='o')
ax[1, 0].set_xlabel('Maximum counts after decimation')
ax[1, 0].set_ylabel('Change in mean lifetime (ns)')
ax[1, 0].set_title('Change in mean lifetime (95 to 99.9 %ile)')

# plot of delta standard deviations
ax[1, 1].plot(max_i_range, std_f_range-std_i_range, marker='o')
ax[1, 1].set_xlabel('Maximum counts after decimation')
ax[1, 1].set_ylabel('Change in standard deviation (ns)')
ax[1, 1].set_title('Change in SD (95 to 99.9 %ile)')

plt.tight_layout()
plt.savefig(f"Scripts/20261202-figs/lifetime_variation_stats.png", dpi=300, bbox_inches='tight')
plt.close()
