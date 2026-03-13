import os
import glob
import pandas as pd
import re
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import csv

# Define the script's working directory
script_working_dir = r"C:\Users\jstep\OneDrive\Desktop\Python 2025\the_dashboard\general_info"

# Define the directory containing the CSV files
csv_directory = r"C:\Users\jstep\OneDrive\Desktop\obs_checker_regal\QC_files\combined"

# Change to the script's working directory
try:
    os.chdir(script_working_dir)
except FileNotFoundError:
    print(f"Script working directory not found: {script_working_dir}")
    exit(1)

# Define output folder for the images
output_folder = "ffid_info_images"
os.makedirs(output_folder, exist_ok=True)
print(f"Ensured folder exists: {output_folder}")

# Find all observerlog_detailed and FinalCOG CSV files
observer_files = glob.glob(os.path.join(csv_directory, "ObserverLog_Detailed_QC_Combined.csv"))
cog_files = glob.glob(os.path.join(csv_directory, "FinalCOG_QC_Combined.csv"))

# Check if any files were found
if not observer_files:
    print(f"No observerlog_detailed_*.csv files found in {csv_directory}")
    exit(1)
if not cog_files:
    print(f"No FinalCOG_combined_*.csv files found in {csv_directory}")
    exit(1)

# Define required columns with exact names (including specified leading spaces for observerlog)
observer_columns = ['File#', 'Line', 'Station', ' Local Date', ' Local Time', ' Trigger Time', ' Sweep Length', ' Source Units']
cog_columns = ['FF ID', 'Decoder Lat', 'Decoder Lon', 'Decoder Elevation']

# Load and combine observerlog_detailed files
observer_dfs = []
for file in observer_files:
    try:
        df = pd.read_csv(
            file,
            header=2,               # Use the third row (index 2) as the header
            quoting=csv.QUOTE_ALL,  # Quote all fields to handle commas within fields
            on_bad_lines='skip',    # Skip lines with parsing errors
            dtype=str               # Read all columns as strings to avoid type issues
        )
        if all(col in df.columns for col in observer_columns):
            observer_dfs.append(df[observer_columns])
            print(f"Successfully loaded: {file}")
        else:
            missing_cols = [col for col in observer_columns if col not in df.columns]
            print(f"Warning: Missing columns {missing_cols} in {file}")
    except Exception as e:
        print(f"Error reading {file}: {e}")
        continue  # Continue with the next file

# Load and combine FinalCOG files
cog_dfs = []
for file in cog_files:
    try:
        df = pd.read_csv(
            file,
            quoting=csv.QUOTE_ALL,
            on_bad_lines='skip',
            dtype=str
        )
        if all(col in df.columns for col in cog_columns):
            cog_dfs.append(df[cog_columns])
            print(f"Successfully loaded: {file}")
        else:
            missing_cols = [col for col in cog_columns if col not in df.columns]
            print(f"Warning: Missing columns {missing_cols} in {file}")
    except Exception as e:
        print(f"Error reading {file}: {e}")
        continue  # Continue with the next file

# Check if valid DataFrames were loaded
if not observer_dfs:
    print("No valid observerlog_detailed files with required columns found.")
    exit(1)
if not cog_dfs:
    print("No valid FinalCOG files with required columns found.")
    exit(1)

# Concatenate DataFrames
observer_df = pd.concat(observer_dfs, ignore_index=True)
cog_df = pd.concat(cog_dfs, ignore_index=True)

# Remove rows with missing critical values
observer_df = observer_df.dropna(subset=['File#'])
cog_df = cog_df.dropna(subset=['FF ID'])

# Function to sanitize FFID for safe filenames
def sanitize_filename(ffid):
    ffid_str = str(ffid)
    ffid_clean = re.sub(r'[^\w\-]', '_', ffid_str)
    if ffid_clean and (ffid_clean[0].isdigit() or ffid_clean[0] == '_'):
        ffid_clean = f"{ffid_clean}"
    return ffid_clean

# Apply sanitization to FFID columns
observer_df['File#'] = observer_df['File#'].apply(sanitize_filename)
cog_df['FF ID'] = cog_df['FF ID'].apply(sanitize_filename)

# Merge DataFrames on FFID
merged_df = pd.merge(
    observer_df,
    cog_df,
    left_on='File#',
    right_on='FF ID',
    how='inner'  # Only keep rows where FFID exists in both
)

# Drop duplicate FFID column
merged_df = merged_df.drop(columns=['FF ID'])

# Check for duplicate FFIDs
if merged_df['File#'].duplicated().any():
    print("Warning: Duplicate 'File#' (FFID) values detected. Using the first occurrence for each.")
    print(f"Duplicate FFIDs: {merged_df[merged_df['File#'].duplicated()]['File#'].tolist()}")
    merged_df = merged_df.drop_duplicates(subset=['File#'], keep='first')

# Check if merged DataFrame is empty
if merged_df.empty:
    print("No matching FFIDs found between observerlog_detailed and FinalCOG files.")
    exit(1)


def create_info_image(ffid, data, output_path):
    # Image dimensions
    width, height = 600, 400
    img = Image.new('RGB', (width, height), color='white')
    draw = ImageDraw.Draw(img)

    # Load the Velseis logo
    logo_path = os.path.join(script_working_dir, "velseis_logo.png")
    try:
        logo = Image.open(logo_path).convert("RGBA")
        # Resize logo to 25% of current size (300px to 75px wide)
        logo_width = 125  # Reduced from 300 to 75 (25%)
        aspect_ratio = logo.height / logo.width
        logo_height = int(logo_width * aspect_ratio)
        logo = logo.resize((logo_width, logo_height), Image.Resampling.LANCZOS)

        # Center the logo at the top
        logo_x = (width - logo_width) // 2
        logo_y = 10  # Small padding from the top
        img.paste(logo, (logo_x, logo_y), logo)  # Use the alpha channel for transparency
    except Exception as e:
        print(f"Error loading logo {logo_path}: {e}")
        # Continue without the logo if it fails

    # Load Arial font with further reduced size to fit all text
    try:
        font_path = "C:/Windows/Fonts/arial.ttf"
        font = ImageFont.truetype(font_path, 24)  # Reduced from 28 to 24 to fit all text
    except Exception as e:
        print(f"Error loading Arial font: {e}. Falling back to default font.")
        font = ImageFont.load_default()

    # Format time to seconds (remove milliseconds if present)
    time_str = data.get(' Local Time', 'N/A')
    if time_str != 'N/A' and '.' in time_str:
        time_str = time_str.split('.')[0]  # Keep only HH:MM:SS

    # Data fields
    fields = [
        f"Date: {data.get(' Local Date', 'N/A')}",
        f"Time: {time_str}",
        f"Line: {data.get('Line', 'N/A')}",
        f"Station: {data.get('Station', 'N/A')}",
        f"Sweep Length: {data.get(' Sweep Length', 'N/A')}",
        f"Source Units: {data.get(' Source Units', 'N/A')}",
        f"Lat: {data.get('Decoder Lat', 'N/A')}",
        f"Long: {data.get('Decoder Lon', 'N/A')}",
        f"Elevation: {data.get('Decoder Elevation', 'N/A')}"
    ]

    # Split fields into labels and values, and find max label width
    labels = [field.split(':')[0] for field in fields]
    values = [field.split(':', 1)[1].strip() for field in fields]

    # Calculate the maximum width of labels for alignment
    max_label_width = 0
    for label in labels:
        label_width = draw.textlength(label + ":", font=font)
        max_label_width = max(max_label_width, label_width)

    # Draw each field, aligning at the colon with dark blue color
    y_position = logo_y + logo_height + 15  # Start text below the logo with reduced padding
    for label, value in zip(labels, values):
        # Draw label (e.g., "Date:")
        label_text = f"{label}:"
        draw.text((20, y_position), label_text, font=font, fill=(0, 51, 102))  # Dark blue

        # Draw value, aligned after the max label width
        value_x = 20 + max_label_width + 10
        draw.text((value_x, y_position), value, font=font, fill=(0, 51, 102))  # Dark blue

        y_position += 30  # Reduced spacing from 35 to 30 to fit all 9 fields

    # Save image
    img.save(output_path, 'PNG')

# Generate images for each FFID
images_generated = 0
for idx, row in merged_df.iterrows():
    ffid = row['File#']
    output_file = os.path.join(output_folder, f"{ffid}.png")

    if os.path.exists(output_file):
        print(f"Skipping image for FFID {ffid}: File already exists at {output_file}")
    else:
        create_info_image(ffid, row, output_file)
        print(f"Generated image for FFID {ffid}: {output_file}")
        images_generated += 1

# Print summary
print(f"Generated {images_generated} images in {os.path.join(script_working_dir, output_folder)}")
print(f"Processed {len(merged_df)} unique FFIDs from {len(observer_files)} observerlog_detailed and {len(cog_files)} FinalCOG files.")