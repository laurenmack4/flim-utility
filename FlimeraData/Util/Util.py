import matplotlib.pyplot as plt
import tifffile
import time
import numpy as np
from tqdm import tqdm

from loguru import logger
from scipy import ndimage
from matplotlib_scalebar.scalebar import ScaleBar
from scipy.ndimage import median_filter

def generate_intensity_sequence(flimera_data,
                                exposure_time: float,
                                remove_outliers: bool = False,
                                save_path: str | None = None) -> np.ndarray:
    """
    Generate an intensity sequence with a mock exposure time from the raw Flimera stream.

    :param flimera_data: the data stream from which to generate the sequence.
    :param exposure_time: the mock exposure time. Units ms.
    :param remove_outliers: whether to apply local median filtering to bad pixels.
    :param save_path: optional, default=None. The path to save the sequence. Note saved if left as None.
    :return: the intensity sequence.
    """
    # Convert exposure time to seconds for ease
    exposure_time_seconds = exposure_time / 1000

    # Calculate the number of frames per mock exposure and the number of timepoints
    frames_per_exposure = int(exposure_time_seconds * flimera_data.frame_rate)
    num_time_points = int(np.floor(flimera_data.acquisition_length / exposure_time_seconds))

    # Initialise numpy array
    sequence = np.zeros((num_time_points, flimera_data.sensor_height, flimera_data.sensor_width))

    for t in tqdm(range(num_time_points), desc="generating time points"):
        start_frame = t * frames_per_exposure
        end_frame = (t + 1) * frames_per_exposure

        sequence[t, :, :] = flimera_data.generate_intensity_image(frame_range=(start_frame, end_frame),
                                                                  remove_outliers=remove_outliers)

    if save_path is not None:
        save_start_time = time.time()
        logger.info(f"Saving sequence to {save_path}")
        resolution = ((1 / (flimera_data.pixel_height / flimera_data.magnification)),
                      (1 / (flimera_data.pixel_width / flimera_data.magnification)))
        tifffile.imwrite(save_path,
                         np.uint16(sequence.reshape(num_time_points, 1, 1, sequence.shape[1], sequence.shape[2])),
                         resolution=resolution,
                         imagej=True, metadata={"axes": "TZCYX",
                                                "finterval": 1 / flimera_data.frame_rate,
                                                "vmin": 0,
                                                "vmax": np.max(sequence)}
                         )
        logger.info(f"Finished saving sequence in {np.round(time.time() - save_start_time, 3)} seconds.")

    return sequence

def average_counts(flux, window=10):
    """
    Averages a flux over a window.
    :param flux: photon flux, array of counts arriving over time.
    :param window: window size in indices.
    """
    cumulative = np.concatenate(([0.0], np.cumsum(flux)))
    frames = np.arange(len(flux))
    start = np.maximum(0, frames - window // 2)
    end = np.minimum(len(flux), frames + (window - window // 2))

    return (cumulative[end] - cumulative[start]) / (end - start)


def calculate_photon_flux(flimera_data, frame_range: tuple = None, plot=True, fig_size: tuple=(6, 4), window: int=0):
    """
    Plot the photon flux arriving at the Flimera.
    :param plot: whether to plot the flux.
    :param flimera_data: the data stream to plot the flux for.
    :param frame_range: optional, default None. The frame range to consider. Defaults to all if none specified.
    :param fig_size: optional, default (6, 4). the size of the figure for plotting.
    :return: list of total photons received each frame.
    """
    flux = []
    start_frame = 0 if frame_range is None else frame_range[0]
    end_frame = flimera_data.num_frames - 1 if frame_range is None else frame_range[1]

    for frame in tqdm(range(start_frame, end_frame), desc="Calculating flux"):
        flux.append(np.sum(flimera_data.generate_intensity_image(frame_range=(frame, frame + 1))))

    t_axis = np.linspace(0, len(flux) * 1 / flimera_data.frame_rate, len(flux))

    if window > 0:
        smoothed_flux = average_counts(flux=flux, window=window)

    if plot:
        fig, ax = plt.subplots(1, 1, figsize=fig_size)
        ax.plot(t_axis, flux, ".", label='raw flux')
        if window > 0:
            ax.plot(t_axis, smoothed_flux, label=f'average over {window} frames')
        ax.set_title("Photon Flux")
        ax.set_xlabel("t (seconds)")
        ax.set_ylabel("Flux")
        ax.legend()

    return flux

def _add_scalebar(flimera_data, ax_obj) -> None:
    """
    Add a scalebar to an image plot.

    :param flimera_data: the dataset which we are plotting from. Required for pixel dimensions.
    :param ax_obj: the axes onto which to add the scalebar.
    :return:
    """
    scalebar = ScaleBar(dx=flimera_data.pixel_width / flimera_data.magnification, units="um", location="lower right", color="white",
                        frameon=False)
    ax_obj.add_artist(scalebar)

def show_saturation(flimera_data, frame_start_index: int, frame_end_index: int, fig_size=(6, 4)) -> None:
    """
    Display a saturation map for a given frame range.

    :param flimera_data: the data stream to calculate the saturation map from.
    :param frame_start_index: The start frame index.
    :param frame_end_index: The end frame index.
    :param fig_size: optional, default (6, 4). The size of the plot.
    :return:
    """
    image = flimera_data.generate_intensity_image(frame_range=(frame_start_index, frame_end_index))

    num_frames = frame_end_index - frame_start_index

    # Normalise the image. Each pixel can record a maximum of 1 photon per frame, so this normalisation yields the
    # percentage normalisation for each pixel.
    image /= num_frames

    fig, ax = plt.subplots(1, 1, figsize=fig_size)
    imshow = ax.imshow(image, cmap="hot", vmin=0, vmax=1)
    plt.colorbar(imshow, ax=ax, label="Saturation")
    ax.set_title(f"Saturation: frames {frame_start_index}:{frame_end_index}")
    ax.set_xticks([])
    ax.set_yticks([])

    _add_scalebar(flimera_data=flimera_data, ax_obj=ax)


def adjust_timings(tcspc_image, timing_calibration):
    """
    Utility method to shift the timings in a TCSPC image according to a timing offset calibration.
    :param tcspc_image: the TCPSC image to adjust
    :param timing_calibration: the pixel timing calibration image
    :return:
    """
    adjusted_tcspc_image = np.zeros(tcspc_image.shape)
    for y in range(tcspc_image.shape[0]):
        for x in range(tcspc_image.shape[1]):
            adjusted_tcspc_image[y, x, :] = np.roll(tcspc_image[y, x, :], -1 * timing_calibration[y, x])
    return adjusted_tcspc_image

def calculate_saturation_map(flimera_dataset, median_filter_kernel_size=3):
    """
    Generate a saturation map for a flimera dataset.

    :param flimera_dataset: the dataset to calculate the saturation map for.
    :param median_filter_kernel_size: the kernel size for median filtering. Set to zero for no filtering.
    :return: the calculated saturation map. Each pixel value is the percentage saturation for that pixel.
    """

    intensity_image = flimera_dataset.generate_intensity_image()

    if median_filter_kernel_size > 0:
        intensity_image = ndimage.median_filter(intensity_image, median_filter_kernel_size)
    num_frames = flimera_dataset.num_frames

    saturation_map = 100 * (intensity_image + 0.) / num_frames
    return saturation_map

def show_overview(flimera_data):
    """
    Utility method to provide an overview of a Flimera dataset. We show:
        1. The intensity image, as well as a median filtered copy
        2. A saturation map, as well as a median-filtered copy
        3. Histograms for the brightest pixel in each quadrant
        4. Log-histograms for the brightest pixel in each quadrant.

    :param flimera_data: the dataset to show an overview of.
    :return: None
    """
    # Show the dataset title
    title_string = f"Overview for dataset {flimera_data.file_path}"
    print(f"{title_string}\n{"_" * len(title_string)}\n")

    # Print some basic information about the dataset
    print(f"* Acquisition length: {flimera_data.acquisition_length} seconds")
    print(f"* Num frames: {flimera_data.num_frames}")

    # Calculate the images that we need
    intensity_image = flimera_data.generate_intensity_image()
    filtered_intensity_image = ndimage.median_filter(intensity_image, 3)
    tcspc_image = flimera_data.generate_TCSPC_image()

    # Display the raw intensity image, and a median-filtered copy
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    normal_imshow = ax[0].imshow(intensity_image, aspect=2, cmap="Greys_r")
    ax[0].set_title("Intensity Image")
    ax[0].set_axis_off()
    fig.colorbar(normal_imshow, ax=ax[0], label="Counts")

    filtered_imshow = ax[1].imshow(ndimage.median_filter(intensity_image, 3), aspect=2, cmap="Greys_r")
    ax[1].set_title("Median Filtered Intensity Image")
    ax[1].set_axis_off()
    fig.colorbar(filtered_imshow, ax=ax[1], label="Counts")

    # Display a saturation map, and one for the median-filtered copy
    saturation_map = calculate_saturation_map(flimera_dataset=flimera_data, median_filter_kernel_size=1)
    filtered_saturation_map = 100 * (filtered_intensity_image + 0.) / flimera_data.num_frames

    vmax_unfiltered = 100 if np.max(saturation_map > 100) else np.max(saturation_map)
    vmax_filtered = 100 if np.max(filtered_saturation_map > 100) else np.max(filtered_saturation_map)

    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    normal_imshow = ax[0].imshow(saturation_map, aspect=2, vmax=vmax_unfiltered, cmap="turbo")

    ax[0].set_title("Saturation Map")
    ax[0].set_axis_off()
    fig.colorbar(normal_imshow, ax=ax[0], label="Saturation (%)")

    filtered_imshow = ax[1].imshow(filtered_saturation_map, aspect=2, vmax=vmax_filtered, cmap="turbo")
    ax[1].set_title("Saturation map after median filtering")
    ax[1].set_axis_off()
    fig.colorbar(filtered_imshow, ax=ax[1], label="Saturation (%)")

    # Now plot our histograms
    np.seterr(divide = 'ignore')
    image_tl = filtered_intensity_image[:intensity_image.shape[0] // 2, :intensity_image.shape[1] // 2]
    tcspc_tl = tcspc_image.image[:intensity_image.shape[0] // 2, :intensity_image.shape[1] // 2]
    hist_loc_tl = np.unravel_index(np.argmax(image_tl), image_tl.shape)

    image_tr = filtered_intensity_image[:intensity_image.shape[0] // 2, intensity_image.shape[1] // 2:]
    tcspc_tr = tcspc_image.image[:intensity_image.shape[0] // 2, intensity_image.shape[1] // 2:, :]
    hist_loc_tr = np.unravel_index(np.argmax(image_tr), image_tr.shape)

    image_bl = filtered_intensity_image[intensity_image.shape[0] // 2:, :intensity_image.shape[1] // 2]
    tcspc_bl = tcspc_image.image[intensity_image.shape[0] // 2:, :intensity_image.shape[1] // 2]
    hist_loc_bl = np.unravel_index(np.argmax(image_bl), image_bl.shape)

    image_br = filtered_intensity_image[intensity_image.shape[0] // 2:, intensity_image.shape[1] // 2:]
    tcspc_br = tcspc_image.image[intensity_image.shape[0] // 2:, intensity_image.shape[1] // 2:]
    hist_loc_br = np.unravel_index(np.argmax(image_br), image_br.shape)

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ax.plot(tcspc_tl[hist_loc_tl[0], hist_loc_tl[1], :], ".", label="Max pixel, top left quadrant")
    ax.plot(tcspc_tr[hist_loc_tr[0], hist_loc_tr[1], :], ".", label="Max pixel, top right quadrant")
    ax.plot(tcspc_bl[hist_loc_bl[0], hist_loc_bl[1], :], ".", label="Max pixel, bottom left quadrant")
    ax.plot(tcspc_br[hist_loc_br[0], hist_loc_br[1], :], ".", label="Max pixel, bottom right quadrant")
    ax.legend()
    ax.set_ylabel("Counts")
    ax.set_xlabel("Time bin")
    ax.set_title("Histograms for the brightest pixel in each quadrant")

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ax.plot(np.log(tcspc_tl[hist_loc_tl[0], hist_loc_tl[1], :]), ".", label="Max pixel, top left quadrant")
    ax.plot(np.log(tcspc_tr[hist_loc_tr[0], hist_loc_tr[1], :]), ".", label="Max pixel, top right quadrant")
    ax.plot(np.log(tcspc_bl[hist_loc_bl[0], hist_loc_bl[1], :]), ".", label="Max pixel, bottom left quadrant")
    ax.plot(np.log(tcspc_br[hist_loc_br[0], hist_loc_br[1], :]), ".", label="Max pixel, bottom right quadrant")
    ax.legend()
    ax.set_ylabel("Log(count)")
    ax.set_xlabel("Time bin")
    ax.set_title("Log Histograms for the brightest pixel in each quadrant")
    np.seterr(divide='warn')

def decimate_data(data, decimation_factor: int = 10):
    """
    decimates the data by a factor of decimation_factor, returning a TCSPC array
    Params
    :param data: FlimeraData dataset
    :param calibration_data: FlimeraCalibration dataset
    :param lifetime_calculator: LifetimeCalculator instance
    :param decimation_factor: factor to decimate the data by
    :param calibrate: whether to use calibration data
    Output
    :return: Decimated FlimeraData dataset
    """
    dim_x = 192
    dim_y = 127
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
        
    return tcspc_arr

def lifetime_distribution(lifetime_image, mode:str='unimodal', title:str=' '):
    """
    function to display the lifetime distribution of a bimodal distribution
    Params
    :param lifetime_image: LifetimeImage dataset
    :param mode: Mode of the distribution ('bimodal' or 'unimodal')
    """

    tau1 = lifetime_image.t0_image * 1e9
    tau1 = tau1[tau1 != 0]

    if mode == 'unimodal':
        tau1_mean = np.mean(tau1)
        tau1_std = np.std(tau1)

        plt.figure(figsize=(8,4))
        edges = np.linspace(tau1.min(), tau1.max(), 80)
        counts, bins, _ = plt.hist(tau1, bins=edges, linewidth=1.5, alpha=0.4, label=f'Lifetimes N={len(tau1)}')

        plt.axvline(x=tau1_mean, color='darkred', label=f'Mean={tau1_mean:.3g}ns', linewidth=2)
        plt.hlines(y=counts.max()//2, xmin=tau1_mean-tau1_std, xmax=tau1_mean+tau1_std, color='darkred', label=f'STDEV={tau1_std:.3g}ns', linewidth=2,
            linestyle='--')

        plt.title('Lifetime distribution ' + title)
        plt.legend(loc='upper right')
        plt.xlabel('Lifetime (ns)')
        plt.ylabel('Number of occurences')
        plt.show()

    elif mode == 'bimodal':
        split = 2.2
        left = tau1[tau1 < split]
        left_mean = np.mean(left)
        left_sd = np.std(left)
        right = tau1[tau1 >= split]
        right_mean = np.mean(right)
        right_sd = np.std(right)

        plt.figure(figsize=(8,4))
        pooled = np.concatenate([left, right])
        edges = np.linspace(pooled.min(), pooled.max(), 80)
        counts, bins, _ = plt.hist(tau1, bins=edges, linewidth=1.5, alpha=0.4, label=f'Lifetimes N={len(tau1)}')

        plt.axvline(x=split, color='black', label=f'Split={split:.3g}ns', linewidth=2, linestyle='--', alpha=0.2)

        plt.axvline(x=left_mean, color='darkred', label=f'Mean={left_mean:.3g}ns', linewidth=2)
        plt.hlines(y=counts.max()//2, xmin=left_mean-left_sd, xmax=left_mean+left_sd, color='darkred', label=f'STDEV={left_sd:.3g}ns', linewidth=2,
            linestyle='--')

        plt.axvline(x=right_mean, color='red', label=f'Mean={right_mean:.3g}ns', linewidth=2)
        plt.hlines(y=counts.max()//2, xmin=right_mean-right_sd, xmax=right_mean+right_sd, color='red', label=f'STDEV={right_sd:.3g}ns', linewidth=2,
            linestyle='--')

        plt.title('Lifetime distribution ' + title)
        plt.legend(loc='upper right')
        plt.xlabel('Lifetime (ns)')
        plt.ylabel('Number of occurences')
        plt.show()

def lifetime_intensity_display(lifetime_image, save = False, saveloc:str='', percentile=100, suptitle:str=''):
    """ function to display the mean lifetime image and intensity image of a dataset"""
    fig, ax = plt.subplots(1, 2)

    cmap = plt.get_cmap('cool')
    cmap.set_bad(color='black')
    lifetime = lifetime_image.average_lifetime_image
    lifetime = np.ma.masked_equal(lifetime, 0)
    im = ax[0].imshow(lifetime*1e9, cmap=cmap, aspect=2)
    cb = plt.colorbar(im, ax=ax[0], location='right', fraction=0.065, pad=0,
                    label='mean lifetime (ns)')
    ax[0].set_axis_off()
    ax[0].set_title(f'Mean Lifetime')

    im = ax[1].imshow(lifetime_image.tcspc_image.intensity_image, cmap='gist_gray', aspect=2, vmax=np.percentile(lifetime_image.tcspc_image.intensity_image, percentile))
    cb = plt.colorbar(im, ax=ax[1], location='right', fraction=0.065, pad=0,
                    label='counts')
    ax[1].set_axis_off()
    ax[1].set_title(f'Intensity')
    plt.suptitle(suptitle)
    plt.tight_layout()
    if save:
        plt.savefig(f'{saveloc}_lifetime_display')