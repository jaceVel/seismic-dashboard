import numpy as np
import matplotlib.pyplot as plt
import segyio
from scipy.signal import correlate, stft, welch, csd, coherence, butter, filtfilt, hamming
from scipy.fft import fft, fftfreq
from scipy.interpolate import interp1d
from matplotlib.colors import LinearSegmentedColormap
import glob
import os
import re

# Register custom colormaps
colors = [(0, 0, 0), (0.5, 0, 0.5), (0, 0, 1), (0, 1, 0), (1, 1, 0), (1, 0.5, 0), (1, 0, 0), (1, 1, 1)]
n_bins = 256
cmap_name = 'custom_rainbow_to_black'
if cmap_name not in plt.colormaps():
    cm = LinearSegmentedColormap.from_list(cmap_name, colors, N=n_bins)
    plt.register_cmap(cmap=cm)

colors = [
    (0, 0, 0), (0, 0, 0.5), (0.5, 0.5, 1), (0, 1, 0), (1, 1, 0),
    (1, 0.5, 0), (1, 0, 0), (1, 0.6, 0.8), (1, 1, 1)
]
n_bins = 256
cmap_name = 'black_to_rainbow_pink_white'
if cmap_name not in plt.colormaps():
    cm = LinearSegmentedColormap.from_list(cmap_name, colors, N=n_bins)
    plt.register_cmap(cmap=cm)

# Unit map and rated max force
UNIT_MAP = {
    5402: "Vibe 7",
    5126: "Vibe 9",
    5399: "Vibe 10",
    5901: "UE3 Pilot"
}
RATED_MAX_FORCE = {
    5402: 80000,
    5126: 80000,
    5901: 80000
}


# Bandpass filter function (kept but not used)
def bandpass_filter(signal, fs, lowcut=2, highcut=120, order=4):
    nyquist = fs / 2
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)

# Parse filename to extract file number, set, date, and time
def parse_filename(filename):
    basename = os.path.basename(filename).replace('.sgy', '')
    match = re.match(r'File_(\d+)_(\d)_(\d{6})_(\d{6})', basename)
    if not match:
        return basename, "Unknown", "Unknown", "Unknown"

    file_number, set_number, date_str, time_str = match.groups()
    year = f"20{date_str[:2]}"
    month = date_str[2:4]
    day = date_str[4:6]
    formatted_date = f"{year}-{month}-{day}"
    formatted_time = f"{time_str[:2]}:{time_str[2:4]}:{time_str[4:6]}"
    return file_number, set_number, formatted_date, formatted_time

# Process SEG-Y file to extract traces and determine vibrator order
def process_segy_file(segy_file, sweep_length=24.0, standalone_mode=False):
    try:
        with segyio.open(segy_file, mode='r', strict=False) as segy:
            n_traces = segy.tracecount
            n_samples = len(segy.samples)
            if n_traces < 5:
                raise ValueError(f"File has only {n_traces} traces, expected at least 5.")
            if n_samples < 2:
                raise ValueError(f"File has only {n_samples} samples, expected at least 2.")

            sample_interval = segy.samples[1] - segy.samples[0]
            time = segy.samples / 1000.0
            if standalone_mode:
                # Mimic standalone code: only vibe1, up to 5 traces
                data = np.zeros((n_samples, min(n_traces, 5)))
                for i in range(min(n_traces, 5)):
                    data[:, i] = segy.trace[i]
                vibe1_id = segy.header[1].get(segyio.tracefield.keys['TraceIdentifier'], 0)
                vibe1_unit = UNIT_MAP.get(vibe1_id, f"Unknown ({vibe1_id})")
                vibe1_traces = data
                vibe2_traces = None
                vibe2_unit = None
                vibe2_signals = None
            else:
                # Original logic: support vibe1 and vibe2
                data = np.zeros((n_samples, n_traces))
                for i in range(min(n_traces, 9)):
                    data[:, i] = segy.trace[i]

                vibe1_unit = None
                vibe2_unit = None
                vibe1_traces = None
                vibe2_traces = None

                if n_traces >= 5:
                    vibe1_id = segy.header[1].get(segyio.tracefield.keys['TraceIdentifier'], 0)
                    vibe1_unit = UNIT_MAP.get(vibe1_id, f"Unknown ({vibe1_id})")
                    vibe1_traces = data[:, :5]
                    if segy.header[0].get(segyio.tracefield.keys['TraceIdentifier'], 0) != 5901:
                        print(f"Warning: Trace 1 in '{segy_file}' is not UE3 Pilot (TraceIdentifier != 5901).")

                if n_traces >= 9:
                    vibe2_id = segy.header[5].get(segyio.tracefield.keys['TraceIdentifier'], 0)
                    vibe2_unit = UNIT_MAP.get(vibe2_id, f"Unknown ({vibe2_id})")
                    vibe2_traces = data[:, 5:9]

    except FileNotFoundError:
        raise FileNotFoundError(f"SEG-Y file '{segy_file}' not found. Please check the file path.")
    except RuntimeError as e:
        print(f"Error opening SEG-Y file: {e}")
        raise

    max_samples = int(sweep_length / (sample_interval / 1000.0))
    if max_samples < len(time):
        time = time[:max_samples]
        data = data[:max_samples, :]
        if vibe1_traces is not None:
            vibe1_traces = vibe1_traces[:max_samples, :]
        if vibe2_traces is not None:
            vibe2_traces = vibe2_traces[:max_samples, :]
    else:
        max_samples = len(time)

    time = np.nan_to_num(time, nan=0.0)
    if vibe1_traces is not None:
        vibe1_traces = np.nan_to_num(vibe1_traces, nan=0.0)
    if vibe2_traces is not None:
        vibe2_traces = np.nan_to_num(vibe2_traces, nan=0.0)

    if vibe1_traces is None or vibe1_traces.size == 0:
        raise ValueError(f"No data loaded from SEG-Y file '{segy_file}'. Check file format and content.")

    # Apply polarity corrections
    if vibe1_traces is not None:
        vibe1_traces[:, 2] = -vibe1_traces[:, 2]  # Reaction mass
        vibe1_traces[:, 3] = -vibe1_traces[:, 3]  # Baseplate
        vibe1_traces[:, 4] = -vibe1_traces[:, 4]  # Summed ground force
        vibe1_signals = {
            'ue3_pilot': vibe1_traces[:, 0],
            'f3_pilot': vibe1_traces[:, 1],
            'reaction_mass': vibe1_traces[:, 2],
            'baseplate': vibe1_traces[:, 3],
            'summed_ground_force': vibe1_traces[:, 4]
        }
    else:
        vibe1_signals = None

    if vibe2_traces is not None:
        vibe2_traces[:, 1] = -vibe2_traces[:, 1]  # Reaction mass
        vibe2_traces[:, 2] = -vibe2_traces[:, 2]  # Baseplate
        vibe2_traces[:, 3] = -vibe2_traces[:, 3]  # Summed ground force
        vibe2_signals = {
            'f3_pilot': vibe2_traces[:, 0],
            'reaction_mass': vibe2_traces[:, 1],
            'baseplate': vibe2_traces[:, 2],
            'summed_ground_force': vibe2_traces[:, 3]
        }
    else:
        vibe2_signals = None

    return time, vibe1_signals, vibe2_signals, vibe1_unit, vibe2_unit

# Plot Summed Ground Force
def plot_summed_ground_force(ax, time, summed_ground_force, title_prefix=""):
    ax.plot(time, summed_ground_force, 'c-', label='SUMMED GROUND FORCE')
    ax.grid(True)
    ax.set_xlabel('Time (s)', fontsize=8)
    ax.set_ylabel('Amplitude', fontsize=8)
    ax.set_title(f'{title_prefix} Summed Ground Force', fontsize=9)
    ax.legend(loc='upper right', fontsize=7)
    ax.set_xlim(0, time[-1])
    ax.set_xticks(np.arange(0, time[-1] + 1, 2))  # Reduced tick frequency
    ax.tick_params(axis='both', which='major', labelsize=7)

def plot_amplitude_spectrogram(ax, time, summed_ground_force, title_prefix="", freq_limit=250, vmin=-60, vmax=0):
    sample_interval = time[1] - time[0]
    fs = 1 / sample_interval

    # Adjust STFT parameters for better resolution
    nperseg = 512
    noverlap = int(0.9 * nperseg)  # 90% overlap for smoother time resolution

    # Compute STFT
    f_act, t_act, Zxx_act = stft(summed_ground_force, fs=fs, nperseg=nperseg, noverlap=noverlap)

    # Normalize by the peak of the STFT magnitude in the 2–250 Hz range
    freq_mask = (f_act >= 2) & (f_act <= 250)
    Zxx_act_relevant = Zxx_act[freq_mask, :]
    peak_act = np.max(np.abs(Zxx_act_relevant)) if np.any(Zxx_act_relevant) else np.max(np.abs(Zxx_act))

    # Convert to dB
    Zxx_act_db = 20 * np.log10(np.abs(Zxx_act) / peak_act + 1e-10)

    # Plot spectrogram
    act_plot = ax.pcolormesh(t_act, f_act, Zxx_act_db, shading='gouraud', cmap='black_to_rainbow_pink_white', vmin=vmin,
                             vmax=vmax)
    cbar = plt.colorbar(act_plot, ax=ax, pad=0.01, format='%.0f', ticks=[-60, -40, -20, 0])
    cbar.set_label('Amplitude (dB)', fontsize=7)
    cbar.ax.tick_params(labelsize=7)
    ax.set_title(f'{title_prefix} Time Variant Spectral Analysis', fontsize=9)
    ax.set_xlabel('Time (s)', fontsize=8)
    ax.set_ylabel('Frequency (Hz)', fontsize=8)
    ax.set_ylim(0, freq_limit)
    ax.set_yticks(np.arange(0, freq_limit + 1, 50))  # Ticks at 0, 50, 100, 150, 200, 250
    ax.set_xticks(np.arange(0, time[-1] + 1, 2))  # Ticks at 0, 2, 4, ..., 24
    ax.set_xlim(0, time[-1])  # Start at 0 seconds, end at sweep length
    ax.tick_params(axis='both', which='major', labelsize=7)

# Plot Cross-correlation
def plot_cross_correlation(ax, time, reference_sweep, actual_sweep, title_prefix=""):
    sample_interval = time[1] - time[0]
    fs = 1 / sample_interval
    dt = sample_interval

    cross_corr = correlate(actual_sweep, reference_sweep, mode='full')
    correlation_lags = np.arange(-(len(reference_sweep) - 1), len(actual_sweep))
    peak_idx = np.argmax(np.abs(cross_corr))
    lag_samples = correlation_lags[peak_idx]
    start_time_error = lag_samples * dt

    lags_in_seconds = correlation_lags * dt
    ax.plot(lags_in_seconds, cross_corr, 'b-')
    ax.axvline(x=start_time_error, color='r', linestyle='--')
    ax.grid(True)
    ax.set_xlabel('Lag (s)', fontsize=8)
    ax.set_ylabel('Correlation Amplitude', fontsize=8)
    ax.set_title(f'{title_prefix} Cross-correlation', fontsize=9)
    ax.set_xlim(-0.1, 0.1)
    ax.tick_params(axis='both', which='major', labelsize=7)

# Plot Correlation Wavelet in dB
def plot_correlation_wavelet_db(ax, time, reference_sweep, actual_sweep, title_prefix="", ghost_spec_left=-40,
                                ghost_spec_right=-60):
    sample_interval = time[1] - time[0]
    fs = 1 / sample_interval
    dt = sample_interval

    cross_corr = np.correlate(actual_sweep, reference_sweep, mode='full')
    lags = np.arange(-(len(reference_sweep) - 1), len(actual_sweep)) * dt
    peak_amplitude = np.max(np.abs(cross_corr))
    cross_corr_db = 20 * np.log10(np.abs(cross_corr) / peak_amplitude)
    cross_corr_db = np.clip(cross_corr_db, -100, 0)

    peak_idx = np.argmax(np.abs(cross_corr))
    left_mask = (lags < lags[peak_idx])
    left_db = cross_corr_db[left_mask]
    left_lags = lags[left_mask]
    left_cross_idx = np.where(left_db <= ghost_spec_left)[0]
    left_cross_lag = left_lags[left_cross_idx[-1]] if left_cross_idx.size > 0 else lags[0]

    right_mask = (lags > lags[peak_idx])
    right_db = cross_corr_db[right_mask]
    right_lags = lags[right_mask]
    right_cross_idx = np.where(right_db <= ghost_spec_right)[0]
    right_cross_lag = right_lags[right_cross_idx[0]] if right_cross_idx.size > 0 else lags[-1]

    ax.plot(lags, cross_corr_db, 'b-')
    ax.axhline(y=ghost_spec_left, color='r', linestyle='--', alpha=0.5)
    ax.axhline(y=ghost_spec_right, color='r', linestyle='--', alpha=0.5)
    ax.axvline(x=left_cross_lag, color='r', linestyle='-', alpha=0.7)
    ax.axvline(x=right_cross_lag, color='r', linestyle='-', alpha=0.7)
    ax.axvline(x=lags[peak_idx], color='k', linestyle='--', alpha=0.5)
    ax.grid(True)
    ax.set_xlabel('Time Lag (s)', fontsize=8)
    ax.set_ylabel('Amplitude (dB)', fontsize=8)
    ax.set_title(f'{title_prefix} Correlation Wavelet (dB)', fontsize=9)
    ax.set_xlim(lags[0], lags[-1])
    ax.set_ylim(-70, 0)
    ax.tick_params(axis='both', which='major', labelsize=7)



# Plot Amplitude Spectrum
def plot_amplitude_spectrum(ax, time, reference_sweep, actual_sweep, title_prefix=""):
    sample_interval = time[1] - time[0]
    fs = 1 / sample_interval
    dt = sample_interval
    n_samples = len(reference_sweep)

    freq = fftfreq(n_samples, dt)
    fft_ref = fft(reference_sweep)
    fft_act = fft(actual_sweep)

    amplitude_ref = np.abs(fft_ref)
    amplitude_ref_db = 20 * np.log10(amplitude_ref / np.max(amplitude_ref) + 1e-10)
    amplitude_act = np.abs(fft_act)
    amplitude_act_db = 20 * np.log10(amplitude_act / np.max(amplitude_act) + 1e-10)

    pos_mask = freq >= 0
    freq_pos = freq[pos_mask]
    ref_db_pos = amplitude_ref_db[pos_mask]
    act_db_pos = amplitude_act_db[pos_mask]

    smooth_window = 91
    smooth_act_db = moving_average(act_db_pos, smooth_window)
    smooth_freq_pos = freq_pos[(smooth_window - 1) // 2: -(smooth_window - 1) // 2]

    significant_freq_mask = ref_db_pos > -60
    freq_min = np.min(freq_pos[significant_freq_mask])
    freq_max = min(np.max(freq_pos[significant_freq_mask]), 120)

    ax.plot(freq_pos, ref_db_pos, 'b-', label='Reference')
    ax.plot(freq_pos, act_db_pos, 'r-', alpha=0.3, label='Actual (Raw)')
    ax.plot(smooth_freq_pos, smooth_act_db, 'r-', linewidth=1.5, label='Actual (Smoothed)')
    ax.grid(True)
    ax.set_xlabel('Frequency (Hz)', fontsize=8)
    ax.set_ylabel('Amplitude (dB)', fontsize=8)
    ax.set_title(f'{title_prefix} Amplitude Spectrum', fontsize=9)
    ax.legend(fontsize=7)
    freq_ticks = np.arange(0, freq_max + 10, 20)  # Reduced tick frequency
    ax.set_xticks(freq_ticks)
    ax.set_xlim(0, freq_max)
    ax.set_ylim(-40, 0)
    ax.tick_params(axis='both', which='major', labelsize=7)

def moving_average(data, window_size):
    return np.convolve(data, np.ones(window_size) / window_size, mode='valid')

# Plot Phase Difference Analysis
def plot_phase_difference(ax, time, reference, actual, title_prefix="", nperseg=64, noverlap=None, window='hann'):
    reference = np.asarray(reference)
    actual = np.asarray(actual)
    if len(reference) != len(actual):
        raise ValueError("Signals must be same length")

    fs = 1 / (time[1] - time[0])
    cross_corr = correlate(actual, reference, mode='full')
    lag = np.argmax(np.abs(cross_corr)) - (len(reference) - 1)

    if abs(lag) > 0:
        actual_shifted = np.roll(actual, -lag)
    else:
        actual_shifted = actual

    if noverlap is None:
        noverlap = int(0.75 * nperseg)

    f, Pxx = welch(reference, fs, nperseg=nperseg, noverlap=noverlap, window=window)
    _, Pyy = welch(actual_shifted, fs, nperseg=nperseg, noverlap=noverlap, window=window)
    _, Pxy = csd(actual_shifted, reference, fs, nperseg=nperseg, noverlap=noverlap, window=window)
    H_tf = np.where(Pxx != 0, Pxy / Pxx, 0)
    phase_tf_rad = np.unwrap(np.angle(H_tf))
    phase_tf = (phase_tf_rad * 180 / np.pi) % 360
    phase_tf = np.where(phase_tf > 180, phase_tf - 360, phase_tf)

    freq_csd, Pxy = csd(actual_shifted, reference, fs, nperseg=nperseg, noverlap=noverlap, window=window)
    phase_csd_rad = np.unwrap(np.angle(Pxy))
    phase_csd = (phase_csd_rad * 180 / np.pi) % 360
    phase_csd = np.where(phase_csd > 180, phase_csd - 360, phase_csd)

    freq_coh, coh_values = coherence(actual_shifted, reference, fs, nperseg=nperseg, noverlap=noverlap, window=window)

    coh_mask = coh_values >= 0.8
    phase_tf_masked = np.where(coh_mask, phase_tf, np.nan)
    phase_csd_masked = np.where(coh_mask, phase_csd, np.nan)

    freq_min = 2
    freq_max = 120
    mask = (f >= freq_min) & (f <= freq_max)

    ax.plot(f[mask], phase_tf_masked[mask], color='lightblue', linestyle='-', linewidth=2)
    ax.plot(freq_csd[mask], phase_csd_masked[mask], 'g-', label='Cross-Spectral', linewidth=1, alpha=0.7)
    ax.axhline(y=10, color='r', linestyle='--', label='±10° Spec')
    ax.axhline(y=-10, color='r', linestyle='--')
    ax.grid(True)
    ax.set_xlabel('Frequency (Hz)', fontsize=8)
    ax.set_ylabel('Phase Difference (deg)', fontsize=8)
    ax.set_title(f'{title_prefix} Phase Difference', fontsize=9)
    ax.legend(loc='lower center', fontsize=7)
    ax.text(0.5, 0.95, 'Good: Within ±10°\nBad: Outside ±10°',
            transform=ax.transAxes, fontsize=6, verticalalignment='top', horizontalalignment='center',
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))
    freq_ticks = np.arange(np.ceil(freq_min / 10) * 10, freq_max + 10, 20)
    ax.set_xticks(freq_ticks)
    ax.set_xlim(freq_min, freq_max)
    ax.tick_params(axis='both', which='major', labelsize=7)

# Plot Total Distortion (THD-based)
def plot_total_distortion(ax, time, reference_sweep, actual_sweep, title_prefix="", num_segments=50, min_freq=2,
                          cycles_per_segment=5):
    sample_interval = time[1] - time[0]
    fs = 1 / sample_interval
    dt = sample_interval
    n_samples = len(time)

    segment_length = int(cycles_per_segment * fs / min_freq)
    step_size = segment_length // 2  # 50% overlap

    # Align segments to start at 1s and end at 23s
    segment_duration = segment_length * sample_interval
    first_start_idx = max(0, int((1.0 - segment_duration / 2) / sample_interval))
    last_start_idx = min(n_samples - segment_length, int((23.0 - segment_duration / 2) / sample_interval))

    if last_start_idx < first_start_idx:
        raise ValueError(f"Cannot align segments within 1–23s: first_start_idx={first_start_idx}, last_start_idx={last_start_idx}")

    num_segments = (last_start_idx - first_start_idx) // step_size + 1
    if num_segments < 1:
        raise ValueError("No segments can be created with given parameters.")

    thd_values = []
    center_times = []
    harmonics_to_consider = 75
    max_harmonic_freq = 1000
    fundamental_freq_range = (2, 120)

    for i in range(num_segments):
        start_idx = first_start_idx + i * step_size
        end_idx = start_idx + segment_length
        if end_idx > n_samples:
            break
        ref_segment = reference_sweep[start_idx:end_idx]
        act_segment = actual_sweep[start_idx:end_idx]

        center_time = time[start_idx] + (time[end_idx - 1] - time[start_idx]) / 2
        if center_time < 0 or center_time > 24:
            continue

        window = hamming(segment_length)
        ref_segment = ref_segment * window
        act_segment = act_segment * window

        freq = fftfreq(segment_length, dt)
        fft_ref = fft(ref_segment)
        fft_act = fft(act_segment)
        pos_mask = freq >= 0
        freq_pos = freq[pos_mask]
        fft_ref_pos = fft_ref[pos_mask]
        fft_act_pos = fft(act_segment)[pos_mask]

        mag_ref = np.abs(fft_ref_pos)
        freq_mask = (freq_pos >= fundamental_freq_range[0]) & (freq_pos <= fundamental_freq_range[1])
        if not np.any(freq_mask):
            continue
        fundamental_idx = np.argmax(mag_ref[freq_mask])
        fundamental_idx = np.where(freq_mask)[0][fundamental_idx]
        fundamental_freq = freq_pos[fundamental_idx]
        if fundamental_freq <= 0:
            continue

        mag_act = np.abs(fft_act_pos)
        freq_resolution = freq_pos[1] - freq_pos[0]
        start_idx_fund = max(0, fundamental_idx - 3)
        end_idx_fund = min(len(mag_act), fundamental_idx + 4)
        fundamental_power = np.sum(mag_act[start_idx_fund:end_idx_fund] ** 2)

        harmonic_power_sum = 0
        for h in range(2, harmonics_to_consider + 2):
            harmonic_freq = fundamental_freq * h
            if harmonic_freq > max_harmonic_freq:
                break
            harmonic_idx = np.argmin(np.abs(freq_pos - harmonic_freq))
            start_idx = max(0, harmonic_idx - 3)
            end_idx = min(len(mag_act), harmonic_idx + 4)
            harmonic_power = np.sum(mag_act[start_idx:end_idx] ** 2)
            harmonic_power_sum += harmonic_power

        thd = 100 * np.sqrt(harmonic_power_sum / fundamental_power) if fundamental_power > 0 else 0
        thd_values.append(thd)
        center_times.append(center_time)
        print(f"{title_prefix} Segment {i}: Time={center_time:.2f}s, THD={thd:.2f}%, Fundamental={fundamental_freq:.2f}Hz")

    if not thd_values:
        print(f"Warning: No valid THD values computed for {title_prefix}.")
        thd_values = [0]
        center_times = [time[0]]

    ax.plot(center_times, thd_values, 'b-', label='THD')
    ax.grid(True)
    ax.set_xlabel('Time (s)', fontsize=8)
    ax.set_ylabel('THD (%)', fontsize=8)
    ax.set_title(f'{title_prefix} THD', fontsize=9)
    ax.legend(loc='upper right', fontsize=7)
    xticks = np.arange(0, 24, 2)
    ax.set_xticks(xticks)
    ax.set_xlim(0, 23)
    y_max = max(max(thd_values) * 1.1, 5) if thd_values else 5  # 10% padding, minimum 5%
    ax.set_ylim(0, y_max)
    ax.tick_params(axis='both', which='major', labelsize=7)

# New functions from the second script
def compute_fundamental_force(reference_sweep, actual_sweep, window_size, time, sample_interval, fundamental_freq_range=(2, 120)):
    n_samples = len(reference_sweep)
    fundamental_force = []
    center_times = []
    fundamental_frequencies = []
    step_size = window_size // 2  # Overlap windows by half

    fs = 1 / (sample_interval / 1000.0)  # Sampling frequency in Hz
    dt = sample_interval / 1000.0  # Sample interval in seconds

    for i in range(0, n_samples - window_size + 1, step_size):
        ref_window = reference_sweep[i:i + window_size]
        act_window = actual_sweep[i:i + window_size]

        window = hamming(window_size)
        ref_window = ref_window * window
        act_window = act_window * window

        freq = fftfreq(window_size, dt)
        fft_ref = fft(ref_window)
        fft_act = fft(act_window)
        pos_mask = freq >= 0
        freq_pos = freq[pos_mask]
        fft_ref_pos = fft_ref[pos_mask]
        fft_act_pos = fft(act_window)[pos_mask]

        mag_ref = np.abs(fft_ref_pos)
        freq_mask = (freq_pos >= fundamental_freq_range[0]) & (freq_pos <= fundamental_freq_range[1])
        if not np.any(freq_mask):
            continue
        fundamental_idx = np.argmax(mag_ref[freq_mask])
        fundamental_idx = np.where(freq_mask)[0][fundamental_idx]
        fundamental_freq = freq_pos[fundamental_idx]
        if fundamental_freq <= 0:
            continue

        mag_act = np.abs(fft_act_pos)
        freq_resolution = freq_pos[1] - freq_pos[0]
        start_idx_fund = max(0, fundamental_idx - 1)
        end_idx_fund = min(len(mag_act), fundamental_idx + 2)
        fundamental_amplitude = np.sqrt(np.sum(mag_act[start_idx_fund:end_idx_fund] ** 2))
        N = window_size
        window_correction = np.sqrt(np.mean(window**2))
        fundamental_force_val = fundamental_amplitude * 2 / (N * window_correction)

        fundamental_force.append(fundamental_force_val)
        fundamental_frequencies.append(fundamental_freq)
        center_time = time[i] + (time[i + window_size - 1] - time[i]) / 2
        center_times.append(center_time)

    return np.array(center_times), np.array(fundamental_force), np.array(fundamental_frequencies)

def plot_fundamental_force(ax, times, fundamental_force, fundamental_frequencies, title_prefix="", vibe_id=None):
    print(f"Plotting fundamental force for {title_prefix}, vibe_id: {vibe_id}")
    print(f"Times shape: {times.shape}, Fundamental Force shape: {fundamental_force.shape}, Min: {np.min(fundamental_force)}, Max: {np.max(fundamental_force)}")
    print(f"Fundamental Frequencies shape: {fundamental_frequencies.shape}, Min: {np.min(fundamental_frequencies)}, Max: {np.max(fundamental_frequencies)}")

    ax.plot(times, fundamental_force, 'b-')
    ax.grid(True)
    ax.set_xlabel('sec', fontsize=10)
    ax.set_ylabel('Force (lbs)', fontsize=10)
    ax.set_title(f'{title_prefix} Fundamental Force', fontsize=9)
    ax.legend(loc='upper right', fontsize=8)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 100000)
    ax.set_xticks(np.arange(0, 25, 2))
    ax.tick_params(axis='both', which='major', labelsize=8)

    if vibe_id is not None and vibe_id in RATED_MAX_FORCE:
        peak_force = np.max(fundamental_force)
        rated_force = RATED_MAX_FORCE[vibe_id]
        force_percent = (peak_force / rated_force) * 100 if rated_force > 0 else 0
        print(f"Fundamental Force Percentage - Peak: {peak_force}, Rated: {rated_force}, Percent: {force_percent:.1f}%")
        ax.text(0.02, 0.98, f'Fundamental Force: {force_percent:.1f}% of {rated_force} lbs',
                transform=ax.transAxes, fontsize=8, verticalalignment='top',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))
    else:
        print(f"Max force unknown - Vibe ID {vibe_id} not in RATED_MAX_FORCE")
        ax.text(0.02, 0.98, 'Fundamental Force: Unknown (Vibe ID not mapped)',
                transform=ax.transAxes, fontsize=8, verticalalignment='top',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))

if __name__ == "__main__":
    root_directory = r'D:\vcloud\DPIRD_Central_Lachlan_Survey_2D-2025_JOB0016\daily_files\dats\Line 2'

    # Find all Vib_Data folders in daily subdirectories
    vib_data_dirs = []
    for subdir in glob.glob(os.path.join(root_directory, '*-*-*')):  # Matches YYYY-MM-DD format
        vib_data_path = os.path.join(subdir, 'Vib_Data')
        if os.path.isdir(vib_data_path):
            vib_data_dirs.append(vib_data_path)

    if not vib_data_dirs:
        print(f"No 'Vib_Data' folders found in subdirectories of '{root_directory}'")
        exit(1)

    # Collect all .sgy files from Vib_Data folders
    sgy_files = []
    for vib_data_dir in vib_data_dirs:
        sgy_files.extend(glob.glob(os.path.join(vib_data_dir, '*.sgy')))

    sgy_files = sorted(sgy_files)
    if not sgy_files:
        print(f"No .sgy files found in any 'Vib_Data' folders")
        exit(1)

    print(f"Found {len(sgy_files)} .sgy files across {len(vib_data_dirs)} 'Vib_Data' folders.")

    sweep_length = 24.0
    window_size_ms = 500

    # Create output folder 'VSS_Images' in the script's directory
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
    output_dir = os.path.join(script_dir, 'VSS_Images')
    os.makedirs(output_dir, exist_ok=True)

    for segy_file in sgy_files:
        print(f"Checking {segy_file}...")
        try:
            # Parse filename for header and image naming
            file_number, set_number, date, time = parse_filename(segy_file)
            header = f"File {file_number}, Set {set_number}, {date} {time}"

            # Extract file number for image naming (e.g., '000108')
            basename = os.path.basename(segy_file).replace('.sgy', '')
            match = re.match(r'File_(\d+)_(\d)_(\d{6})_(\d{6})', basename)
            if match:
                file_number = match.group(1)
            else:
                file_number = basename  # Fallback if regex fails

            # Replace colons in time with hyphens for valid filename
            safe_time = time.replace(':', '-')

            # Check if the image already exists
            image_filename = f"{file_number}.png"
            image_filepath = os.path.join(output_dir, image_filename)
            if os.path.exists(image_filepath):
                print(f"Image '{image_filename}' already exists. Skipping {segy_file}.")
                continue

            print(f"Processing {segy_file}...")

            # Load data
            time_data, vibe1_signals, vibe2_signals, vibe1_unit, vibe2_unit = process_segy_file(
                segy_file, sweep_length, standalone_mode=False
            )

            # Debug signal amplitudes
            print(f"File {segy_file}:")
            print(f"  Max ue3_pilot: {np.max(np.abs(vibe1_signals['ue3_pilot']))}")
            print(f"  Max summed_ground_force: {np.max(np.abs(vibe1_signals['summed_ground_force']))}")
            if vibe2_signals is not None:
                print(f"  Max vibe2 summed_ground_force: {np.max(np.abs(vibe2_signals['summed_ground_force']))}")

            # Determine number of vibrators and order
            vibe1_id = 5901 if vibe1_unit == "UE3 Pilot" else 5402 if vibe1_unit == "Vibe 7" else 5126
            vibes = [(vibe1_unit, vibe1_signals, vibe1_id)]
            if vibe2_signals is not None:
                vibe2_id = 5126 if vibe2_unit == "Vibe 9" else 5402 if vibe2_unit == "Vibe 7" else 5901
                vibes.append((vibe2_unit, vibe2_signals, vibe2_id))

            # Adjust grid: 3 rows per vibe
            n_rows = 3 * len(vibes)
            height_ratios = [0.8, 0.6, 0.8] * len(vibes)

            # Create figure for this file
            fig = plt.figure(figsize=(15, 9))
            fig.set_facecolor('white')
            gs = fig.add_gridspec(n_rows, 3, height_ratios=height_ratios, hspace=0.6, wspace=0.3)

            # Add page header
            fig.suptitle(header, fontsize=12, y=0.98)

            # Compute window size in samples
            sample_interval = (time_data[1] - time_data[0]) * 1000
            window_size = int(window_size_ms / sample_interval)

            # Plot vibrators
            for i, (unit, signals, vibe_id) in enumerate(vibes):
                row_start = i * 3
                # First row: Summed Ground Force and Spectrogram
                ax1 = fig.add_subplot(gs[row_start, 0:2])
                plot_summed_ground_force(ax1, time_data, signals['summed_ground_force'], unit)

                ax2 = fig.add_subplot(gs[row_start, 2])
                plot_amplitude_spectrogram(ax2, time_data, signals['summed_ground_force'], unit, freq_limit=250)

                # Second row: Cross-correlation, Correlation Wavelet, Fundamental Force
                ax3 = fig.add_subplot(gs[row_start + 1, 0])
                plot_cross_correlation(ax3, time_data,
                                      signals['ue3_pilot'] if 'ue3_pilot' in signals else vibes[0][1]['ue3_pilot'],
                                      signals['summed_ground_force'], unit)

                ax4 = fig.add_subplot(gs[row_start + 1, 1])
                plot_correlation_wavelet_db(ax4, time_data,
                                           signals['ue3_pilot'] if 'ue3_pilot' in signals else vibes[0][1]['ue3_pilot'],
                                           signals['summed_ground_force'], unit)

                ax5 = fig.add_subplot(gs[row_start + 1, 2])
                times, fundamental_force, freqs = compute_fundamental_force(
                    signals['ue3_pilot'] if 'ue3_pilot' in signals else vibes[0][1]['ue3_pilot'],
                    signals['summed_ground_force'], window_size, time_data, sample_interval
                )
                plot_fundamental_force(ax5, times, fundamental_force, freqs, unit, vibe_id=vibe_id)

                # Third row: Phase Difference, Amplitude Spectrum, Total Distortion
                ax6 = fig.add_subplot(gs[row_start + 2, 0])
                plot_phase_difference(ax6, time_data,
                                     signals['ue3_pilot'] if 'ue3_pilot' in signals else vibes[0][1]['ue3_pilot'],
                                     signals['summed_ground_force'], unit, nperseg=64)

                ax7 = fig.add_subplot(gs[row_start + 2, 1])
                plot_amplitude_spectrum(ax7, time_data,
                                       signals['ue3_pilot'] if 'ue3_pilot' in signals else vibes[0][1]['ue3_pilot'],
                                       signals['summed_ground_force'], unit)

                ax8 = fig.add_subplot(gs[row_start + 2, 2])
                plot_total_distortion(ax8, time_data,
                                     signals['ue3_pilot'] if 'ue3_pilot' in signals else vibes[0][1]['ue3_pilot'],
                                     signals['summed_ground_force'], unit)

            # Adjust margins
            fig.subplots_adjust(top=0.95, bottom=0.05, left=0.05, right=0.95)
            plt.tight_layout(rect=[0, 0, 1, 0.95])

            # Save the figure as an image
            try:
                fig.savefig(image_filepath, dpi=300, bbox_inches='tight')
                print(f"Plot for {segy_file} saved to '{image_filepath}'")
            except Exception as save_error:
                print(f"Failed to save image '{image_filename}': {save_error}")
                continue
            finally:
                plt.close(fig)

        except Exception as e:
            print(f"Failed to process {segy_file}: {e}")
            continue

    print(f"All plots saved in '{output_dir}'")