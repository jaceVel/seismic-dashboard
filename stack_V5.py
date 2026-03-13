import segyio
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import signal, interpolate
import gc
import psutil
import pickle
import json
import matplotlib.cm as cm
from datetime import datetime
from multiprocessing import Pool
import traceback

# Ensure non-interactive matplotlib backend
import matplotlib
matplotlib.use('Agg')

# Directories and parameters
input_dir = r"D:\GA_NSW_2025\production\Job_0016_line_2\CSG_SEGY"
save_folder = r"C:\Users\jstep\OneDrive\Desktop\Python 2025\the_dashboard\stack\velocity_profiles"
velocity_profiles_folder = os.path.join(save_folder, "velocity_profiles")
if not os.path.exists(save_folder):
    os.makedirs(save_folder)
if not os.path.exists(velocity_profiles_folder):
    os.makedirs(velocity_profiles_folder)

# Parameters
trace_separation = 10  # meters
bin_size = 5  # meters
f_low = 5  # Hz
f_high = 120  # Hz
agc_window = 1  # seconds
mute_threshold = 1.3  # Default mute threshold
window_length = 1.0  # Window length for Gaussian AGC in Part 2 (seconds)
SAVE_NMO_PLOTS = False  # Option to save NMO plots

# Gaussian AGC (from Part 1)
def gaussian_agc(data, dt, window_length):
    num_traces, nt = data.shape
    agc_data = np.zeros_like(data)
    window_samples = int(window_length / dt)
    if window_samples % 2 == 0:
        window_samples += 1
    gauss_window = signal.gaussian(window_samples, std=window_samples / 6)
    gauss_window /= gauss_window.sum()
    for i in range(num_traces):
        trace = data[i]
        energy = signal.convolve(trace ** 2, gauss_window, mode='same', method='fft')
        rms = np.sqrt(np.maximum(energy, 0)) + 1e-10
        agc_data[i] = trace / rms ** 0.5
    return agc_data

# Gaussian AGC for Part 2 (post-stack)
def gaussian_agc_part2(data, dt, window_length):
    num_traces, nt = data.shape
    agc_data = np.zeros_like(data)
    window_samples = int(window_length / dt)
    if window_samples % 2 == 0:
        window_samples += 1
    gauss_window = signal.gaussian(window_samples, std=window_samples / 6)
    gauss_window /= gauss_window.sum()
    for i in range(num_traces):
        trace = data[i]
        energy = signal.convolve(trace ** 2, gauss_window, mode='same', method='fft')
        rms = np.sqrt(np.maximum(energy, 0)) + 1e-6
        agc_data[i] = trace / rms
    return agc_data

# Bandpass filter
def bandpass_filter(data, dt, f_low, f_high):
    num_traces, nt = data.shape
    filtered_data = np.zeros_like(data)
    freq = np.fft.fftfreq(nt, dt)
    for i in range(num_traces):
        spec = np.fft.fft(data[i])
        mask = (np.abs(freq) >= f_low) & (np.abs(freq) <= f_high)
        spec *= mask
        filtered_data[i] = np.real(np.fft.ifft(spec))
    return filtered_data

# NMO correction functions
def nmo1(seis, velocity_interp, mute=mute_threshold):
    off = np.abs(seis['offset'])
    dt = seis['dt'][1] - seis['dt'][0]
    nt = seis['data'].shape[1]
    ta = np.arange(0.0, nt * dt, dt)
    if np.any(np.isnan(off)):
        off = np.nan_to_num(off, 0)
    to, goff = np.meshgrid(ta, off)
    vel_t = velocity_interp(ta)
    tc = np.zeros_like(to)
    for i in range(len(off)):
        tc[i] = np.sqrt(ta ** 2 + (goff[i] ** 2 / vel_t ** 2))
    nmo_data = moveout(seis['data'], ta, tc, mute, seis, velocity_interp)
    return nmo_data

def moveout(data, ta, tc, mute, seis, velocity_interp):
    num_traces, nt = data.shape
    nmo_data = np.zeros_like(data)
    for i in range(num_traces):
        offset = np.abs(seis['offset'][i])
        stretch = np.zeros_like(ta)
        valid_times = ta > 0
        vel_t = velocity_interp(ta)
        stretch[valid_times] = np.sqrt(ta[valid_times] ** 2 + (offset ** 2 / vel_t[valid_times] ** 2)) / ta[valid_times]
        mute_zone = stretch > mute
        nmo_data[i] = np.interp(tc[i], ta, data[i], left=0, right=0)
        nmo_data[i, mute_zone] = 0
    return nmo_data

# Save processed file plot
def save_processed_plot(data, tv, filename, title):
    plt.figure(figsize=(12, 8))
    plt.imshow(data.T, aspect='auto', cmap='seismic', extent=[0, data.shape[0], tv[-1], tv[0]])
    plt.title(title, fontsize=14)
    plt.xlabel("Trace", fontsize=12)
    plt.ylabel("Time (s)", fontsize=12)
    plt.colorbar(label="Amplitude")
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

# Save full stack plot
def save_full_stack(stacked_data, tv, fold, cmp_bins, num_bins, sample_rate, num_samples, total_traces, times, velocities, line_name, output_folder, segy_filename):
    print(f"Saving full stack plot for {segy_filename}...")
    try:
        fig = plt.figure(figsize=(16, 10))
        ax_stack = fig.add_axes([0, 0, 1, 1])  # Full figure for stack plot
        vmin, vmax = np.percentile(stacked_data, [2, 98])  # 2nd and 98th percentiles
        ax_stack.imshow(stacked_data.T, aspect='auto', cmap='seismic',
                        extent=[0, stacked_data.shape[0], tv[-1], tv[0]],
                        vmin=vmin, vmax=vmax)
        ax_stack.axis('off')  # Remove axes

        # Add total traces and max fold text at the bottom
        text_str = f"Total Traces: {total_traces} | Max Fold: {np.max(fold):.0f}"
        ax_stack.text(0.5, 0.02, text_str, transform=ax_stack.transAxes, fontsize=30,
                      color='white', ha='center', va='bottom',
                      bbox=dict(facecolor='black', alpha=0.5, edgecolor='none'))

        # Extract the last 5 digits from the SEG-Y filename (excluding .segy)
        base_filename = os.path.splitext(segy_filename)[0]
        last_five_digits = base_filename[-5:] if len(base_filename) >= 5 else base_filename.zfill(5)
        filename = os.path.join(output_folder, f'{last_five_digits}.png')
        plt.savefig(filename, dpi=130, bbox_inches='tight', pad_inches=0)
        # Optional: Reduce DPI to speed up plotting if needed
        # plt.savefig(filename, dpi=100, bbox_inches='tight', pad_inches=0)
        plt.close()
        print(f"Full stack saved to: {filename}")
    except Exception as e:
        print(f"Error saving plot for {segy_filename}: {str(e)}")
        traceback.print_exc()

# Load or initialize processed files tracking
def load_processed_files(tracking_file):
    if os.path.exists(tracking_file):
        with open(tracking_file, 'r') as f:
            return set(json.load(f))
    return set()

def save_processed_files(processed_files, tracking_file):
    try:
        with open(tracking_file, 'w') as f:
            json.dump(list(processed_files), f)
    except Exception as e:
        print(f"Error saving tracking file {tracking_file}: {str(e)}")

# Process single SEG-Y file
def process_segy_file(filename, velocity_interp, processed_folder, save_nmo_plots):
    filepath = os.path.join(input_dir, filename)
    print(f"Processing file: {filename}")
    try:
        with segyio.open(filepath, "r", strict=False) as segyfile:
            segyfile.mmap()
            sample_rate = segyfile.bin[segyio.BinField.Interval] / 1000  # ms to s
            num_samples = segyfile.bin[segyio.BinField.Samples]
            num_traces = segyfile.tracecount
            trace_data = segyfile.trace.raw[:].copy()
            source_points = np.array([int.from_bytes(segyfile.header[i].buf[16:20], 'big', signed=False) / 100
                                      for i in range(num_traces)])
            receiver_points = np.array([int.from_bytes(segyfile.header[i].buf[180:184], 'big', signed=False) / 100
                                        for i in range(num_traces)])
            offsets = (receiver_points - source_points) * trace_separation
            cmps = (source_points + receiver_points) / 2.0 * trace_separation
            dt = sample_rate / 1000
            agc_data = gaussian_agc(trace_data, dt, agc_window)
            filtered_data = bandpass_filter(agc_data, dt, f_low, f_high)
            balanced_data = np.zeros_like(filtered_data)
            for i in range(num_traces):
                max_abs = np.max(np.abs(filtered_data[i]))
                if max_abs != 0:
                    balanced_data[i] = filtered_data[i] / max_abs
            tv = np.arange(0, num_samples * sample_rate, sample_rate) / 1000
            seis = {'data': balanced_data, 'offset': offsets, 'dt': tv}
            nmo_data = nmo1(seis, velocity_interp)
            if save_nmo_plots:
                processed_filename = os.path.join(processed_folder, f"{filename}_processed.png")
                save_processed_plot(nmo_data, tv, processed_filename, f"Processed {filename} (AGC + Bandpass + NMO)")
            return seis, cmps, sample_rate, num_samples, num_traces, tv, nmo_data
    except Exception as e:
        print(f"Error processing {filename}: {str(e)}")
        traceback.print_exc()
        return None

# Plotting worker function for Pool
def plot_worker(args):
    (stacked_data, tv, fold, cmp_bins, num_bins, sample_rate, num_samples,
     total_traces, times, velocities, line_name, output_folder, segy_filename) = args
    save_full_stack(stacked_data, tv, fold, cmp_bins, num_bins, sample_rate, num_samples,
                    total_traces, times, velocities, line_name, output_folder, segy_filename)
    gc.collect()

# Main processing
if __name__ == '__main__':
    p = psutil.Process()
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

    # Initialize plotting pool
    # Use 3 processes for plotting to keep up with stacking
    # Adjust to 2 or 4 based on system resources (CPU cores, memory)
    plot_pool = Pool(processes=2)

    try:
        # Get list of velocity profile files
        velocity_profile_files = [f for f in os.listdir(velocity_profiles_folder) if f.endswith('.txt')]
        if not velocity_profile_files:
            raise ValueError(f"No velocity profile files found in {velocity_profiles_folder}")

        for velocity_profile_file in velocity_profile_files:
            line_name = os.path.splitext(velocity_profile_file)[0]
            print(f"\nProcessing velocity profile: {line_name}")

            output_folder = os.path.join(save_folder, line_name)
            processed_folder = os.path.join(output_folder, f"Processed_Files_Line_{line_name}")
            full_stack_folder = os.path.join(output_folder, f"Brute Stack For Line {line_name}")
            if not os.path.exists(output_folder):
                os.makedirs(output_folder)
            if not os.path.exists(processed_folder):
                os.makedirs(processed_folder)
            if not os.path.exists(full_stack_folder):
                os.makedirs(full_stack_folder)

            tracking_file = os.path.join(output_folder, f"processed_files_line_{line_name}.json")
            stack_save_path = os.path.join(output_folder, f"cdp_stack_line_{line_name}.npy")
            metadata_save_path = os.path.join(output_folder, f"metadata_line_{line_name}.pkl")

            velocity_profile_path = os.path.join(velocity_profiles_folder, velocity_profile_file)
            try:
                velocity_data = np.loadtxt(velocity_profile_path, delimiter=",")
                times = velocity_data[:, 0]
                velocities = velocity_data[:, 1]
                velocity_interp = interpolate.interp1d(times, velocities, bounds_error=False, fill_value="extrapolate")
            except Exception as e:
                print(f"Error loading velocity profile {velocity_profile_path}: {str(e)}")
                continue

            processed_files = load_processed_files(tracking_file)
            print(f"Previously processed files: {len(processed_files)}")

            print("Scanning for SEG-Y files...")
            segy_files = [f for f in os.listdir(input_dir) if f.endswith('.segy') and f not in processed_files]
            total_new_files = len(segy_files)
            print(f"Total new files to process: {total_new_files}")
            if not segy_files and not processed_files:
                print("No SEG-Y files found and no previously processed files. Skipping line.")
                continue

            stacked_data = None
            fold = None
            cmp_bins = None
            num_bins = None
            sample_rate = None
            num_samples = None
            total_traces = 0
            tv = None
            cmps_all = np.array([])
            file_count = len(processed_files)

            if os.path.exists(stack_save_path) and os.path.exists(metadata_save_path):
                print("Loading existing stack and metadata...")
                try:
                    stacked_data = np.load(stack_save_path)
                    with open(metadata_save_path, 'rb') as f:
                        metadata = pickle.load(f)
                    fold = metadata['fold']
                    cmp_bins = metadata['cmp_bins']
                    num_bins = metadata['num_bins']
                    sample_rate = metadata['sample_rate']
                    num_samples = metadata['num_samples']
                    total_traces = metadata['total_traces']
                    tv = metadata['tv']
                    cmps_all = metadata.get('cmps_all', np.array([]))
                    print(f"Existing stack loaded: {num_bins} bins, {total_traces} traces")
                except Exception as e:
                    print(f"Error loading existing stack/metadata: {str(e)}. Starting fresh.")
                    stacked_data = None

            for filename in segy_files:
                file_count += 1
                current_time = datetime.now().strftime("%d/%m/%y %H:%M")
                filename_time = datetime.now().strftime("%d-%m-%y_%H-%M")

                # Process single file
                result = process_segy_file(filename, velocity_interp, processed_folder, SAVE_NMO_PLOTS)
                if result is None:
                    processed_files.add(filename)  # Mark as processed to skip in future runs
                    save_processed_files(processed_files, tracking_file)
                    print(f"Skipped file {file_count}: {filename} due to processing error")
                    continue

                try:
                    seis, cmps, new_sample_rate, new_num_samples, num_traces, new_tv, nmo_data = result
                    new_cmps_all = cmps
                    cmps_all = np.hstack([cmps_all, new_cmps_all]) if cmps_all.size > 0 else new_cmps_all
                    cmp_min, cmp_max = np.min(cmps_all), np.max(cmps_all)
                    new_cmp_bins = np.arange(cmp_min, cmp_max + bin_size, bin_size)
                    new_num_bins = len(new_cmp_bins) - 1

                    if stacked_data is None:
                        sample_rate = new_sample_rate
                        num_samples = new_num_samples
                        tv = new_tv
                        cmp_bins = new_cmp_bins
                        num_bins = new_num_bins
                        stacked_data = np.zeros((num_bins, num_samples))
                        fold = np.zeros(num_bins, dtype=int)
                    elif new_num_bins > num_bins or new_sample_rate != sample_rate or new_num_samples != num_samples:
                        print("Resizing stack due to new CMP range or sample mismatch...")
                        old_stacked_data = stacked_data
                        old_fold = fold
                        old_cmp_bins = cmp_bins
                        stacked_data = np.zeros((new_num_bins, new_num_samples))
                        fold = np.zeros(new_num_bins, dtype=int)
                        for i in range(len(old_cmp_bins) - 1):
                            bin_center = (old_cmp_bins[i] + old_cmp_bins[i + 1]) / 2
                            new_bin_idx = np.searchsorted(new_cmp_bins, bin_center, side='right') - 1
                            if 0 <= new_bin_idx < new_num_bins:
                                stacked_data[new_bin_idx] += old_stacked_data[i]
                                fold[new_bin_idx] += old_fold[i]
                        cmp_bins = new_cmp_bins
                        num_bins = new_num_bins
                        sample_rate = new_sample_rate
                        num_samples = new_num_samples
                        tv = new_tv

                    print("Stacking data...")
                    total_traces += num_traces
                    trace_start = len(cmps_all) - len(new_cmps_all)
                    for i in range(num_traces):
                        global_idx = trace_start + i
                        bin_idx = np.searchsorted(cmp_bins, cmps_all[global_idx], side='right') - 1
                        if 0 <= bin_idx < num_bins:
                            stacked_data[bin_idx] += nmo_data[i]
                            fold[bin_idx] += 1
                    del nmo_data
                    gc.collect()

                    # Apply Gaussian AGC (Part 2 style)
                    dt = sample_rate / 1000.0
                    stacked_data_agc = gaussian_agc_part2(stacked_data, dt, window_length)

                    # Save stack and metadata
                    np.save(stack_save_path, stacked_data)
                    metadata = {
                        'fold': fold,
                        'tv': tv,
                        'cmp_bins': cmp_bins,
                        'num_bins': num_bins,
                        'sample_rate': sample_rate,
                        'num_samples': num_samples,
                        'total_traces': total_traces,
                        'cmp_min': np.min(cmp_bins) if cmp_bins is not None else 0,
                        'cmp_max': np.max(cmp_bins) if cmp_bins is not None else 0,
                        'times': times,
                        'velocities': velocities,
                        'cmps_all': cmps_all
                    }
                    with open(metadata_save_path, 'wb') as f:
                        pickle.dump(metadata, f)

                    # Submit plotting task to pool
                    plot_pool.apply_async(plot_worker, args=((
                        stacked_data_agc.copy(), tv, fold.copy(), cmp_bins, num_bins,
                        sample_rate, num_samples, total_traces, times, velocities,
                        line_name, full_stack_folder, filename
                    ),))

                    # Update processed files
                    processed_files.add(filename)
                    save_processed_files(processed_files, tracking_file)
                    print(f"Processed file {file_count}: {filename}")
                    print(f"Updated stack: {num_bins} bins, {total_traces} traces")

                except Exception as e:
                    print(f"Error stacking {filename}: {str(e)}")
                    traceback.print_exc()
                    processed_files.add(filename)  # Mark as processed to skip in future runs
                    save_processed_files(processed_files, tracking_file)
                    print(f"Skipped file {file_count}: {filename} due to stacking error")
                    continue

            print(f"Processing complete for {line_name}!")
            print(f"Processed {total_new_files} new SEG-Y files")
            print(f"Total processed files: {len(processed_files)}")
            print(f"CDP stack saved to: {stack_save_path}")
            print(f"Metadata saved to: {metadata_save_path}")

    finally:
        # Close and join the plotting pool
        plot_pool.close()
        plot_pool.join()

    print("\nAll velocity profiles processed!")