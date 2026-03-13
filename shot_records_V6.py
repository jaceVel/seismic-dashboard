import segyio
import numpy as np
import matplotlib.pyplot as plt
import os
from multiprocessing import Pool, cpu_count
import gc
import psutil
from scipy.signal import windows, convolve

# Directories
input_dir = r"D:\GA_NSW_2025\production\Job_0016_line_2\CSG_SEGY"
script_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(script_dir, "segy_images")

# Create output directory if it doesn't exist
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Parameters
agc_window = 1  # seconds
clip_percentile = 95  # Reduced from 99 to avoid extreme values
gain_limit = 5.0  # New: Limit maximum AGC gain to prevent over-amplification

# Gaussian AGC function with gain limit and smoother window
def gaussian_agc(data, dt, window_length):
    num_traces, nt = data.shape
    agc_data = np.zeros_like(data)
    window_samples = int(window_length / dt)
    if window_samples % 2 == 0:
        window_samples += 1
    # Increased std for smoother gain (was window_samples / 6)
    gauss_window = windows.gaussian(window_samples, std=window_samples / 4)
    gauss_window /= gauss_window.sum()
    for i in range(num_traces):
        trace = data[i]
        energy = convolve(trace ** 2, gauss_window, mode='same', method='fft')
        rms = np.sqrt(np.maximum(energy, 0)) + 1e-10
        # Apply gain limit to prevent over-amplification
        gain = np.minimum(1 / rms, gain_limit)
        agc_data[i] = trace * gain  # Changed to multiplication for clarity
    return agc_data

# Plotting function with adjusted normalization and color scaling
def save_segy_plot(data, tv, filename, title):
    data = np.copy(data)
    if np.any(data != 0) and not np.all(np.isnan(data)):
        # Use lower percentile for clipping
        max_abs = np.percentile(np.abs(data[~np.isnan(data)]), clip_percentile)
        if max_abs > 0:
            data = np.clip(data, -max_abs, max_abs) / max_abs
            # Apply additional scaling to reduce contrast (optional)
            data *= 0.8  # Scale down amplitudes by 80%
    else:
        print(f"Warning: Data for {filename} is all zeros or NaN, skipping plot.")
        return False

    plt.figure(figsize=(12, 8))
    # Adjusted vmin/vmax for subtler colors
    plt.imshow(data.T, aspect='auto', cmap='seismic', extent=[0, data.shape[0], tv[-1], tv[0]], vmin=-0.8, vmax=0.8)
    plt.axis('off')
    plt.savefig(filename, dpi=150, bbox_inches='tight', pad_inches=0)
    plt.close()
    return True

# Process a single SEG-Y file
def process_segy_file(filename):
    base_name = os.path.splitext(filename)[0]
    last_five_digits = base_name[-5:] if len(base_name) >= 5 else base_name
    output_filename = os.path.join(output_dir, f"{last_five_digits}.png")

    if os.path.exists(output_filename):
        print(f"Image already exists for {filename}: {output_filename}, skipping.")
        return filename

    filepath = os.path.join(input_dir, filename)
    print(f"Processing file: {filename}")
    try:
        with segyio.open(filepath, "r", strict=False) as segyfile:
            segyfile.mmap()
            sample_rate = segyfile.bin[segyio.BinField.Interval] / 1000  # ms to s
            num_samples = segyfile.bin[segyio.BinField.Samples]
            trace_data = segyfile.trace.raw[:].copy()
            dt = sample_rate / 1000

            print(f"Raw data min/max for {filename}: {np.min(trace_data):.4f}/{np.max(trace_data):.4f}")
            if np.all(trace_data == 0) or np.all(np.isnan(trace_data)):
                print(f"Error: Raw data for {filename} is all zeros or NaN")
                return None

            agc_data = gaussian_agc(trace_data, dt, agc_window)

            print(f"AGC data min/max for {filename}: {np.min(agc_data):.4f}/{np.max(agc_data):.4f}")
            if np.all(agc_data == 0) or np.all(np.isnan(agc_data)):
                print(f"Error: AGC data for {filename} is all zeros or NaN")
                return None

            tv = np.arange(0, num_samples * sample_rate, sample_rate) / 1000
            success = save_segy_plot(agc_data, tv, output_filename, f"AGC-Processed Seismic Data: {filename}")
            if not success:
                return None
        return filename
    except Exception as e:
        print(f"Error processing {filename}: {str(e)}")
        return None

# Main processing
if __name__ == '__main__':
    p = psutil.Process()
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

    segy_files = [f for f in os.listdir(input_dir) if f.endswith('.segy')]
    segy_files_to_process = []
    for f in segy_files:
        base_name = os.path.splitext(f)[0]
        last_five_digits = base_name[-5:] if len(base_name) >= 5 else base_name
        output_filename = os.path.join(output_dir, f"{last_five_digits}.png")
        if not os.path.exists(output_filename):
            segy_files_to_process.append(f)
        else:
            print(f"Image already exists for {f}: {output_filename}, skipping.")

    total_files = len(segy_files_to_process)
    print(f"Found {len(segy_files)} SEG-Y files, {total_files} need processing")
    if not segy_files_to_process:
        print("No SEG-Y files need processing. All images already exist.")
        exit()

    total_cores = cpu_count()
    num_processes = min(10, total_cores - int(0.2 * total_cores))
    print(f"Using {num_processes} processes out of {total_cores} CPU cores")

    batch_size = 100
    processed_files = []
    for batch_start in range(0, total_files, batch_size):
        batch_end = min(batch_start + batch_size, total_files)
        batch_files = segy_files_to_process[batch_start:batch_end]
        print(f"Processing batch: files {batch_start} to {batch_end - 1}")
        with Pool(processes=num_processes) as pool:
            results = pool.map(process_segy_file, batch_files)
            processed_files.extend([r for r in results if r is not None])
            pool.close()
            pool.join()
        gc.collect()

    print(f"\nProcessing complete!")
    print(f"Generated AGC-processed images for {len(processed_files)} SEG-Y files")
    print(f"Images saved to: {output_dir}")