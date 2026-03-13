import os
import glob
import pandas as pd
import matplotlib

# Set non-interactive backend for multiprocessing
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import geopandas as gpd
import contextily as ctx
from shapely.geometry import Point
import matplotlib.image as mpimg
import numpy as np
import re
from PIL import Image
import multiprocessing
from functools import partial

# Define the script's working directory
script_working_dir = r"C:\Users\jstep\OneDrive\Desktop\Python 2025\the_dashboard\sattelite"

# Define the directory containing the CSV files
csv_directory = r"C:\Users\jstep\OneDrive\Desktop\obs_checker_regal\QC_files\combined"

# Change to the script's working directory
try:
    os.chdir(script_working_dir)
except FileNotFoundError:
    print(f"Script working directory not found: {script_working_dir}")
    exit(1)

# Define folder name for trail images
trail_folder = "trail_images"

# Create trail folder if it doesn't exist
os.makedirs(trail_folder, exist_ok=True)
print(f"Ensured folder exists: {trail_folder}")

# Find all FinalCOG CSV files in the CSV directory
cog_files = glob.glob(os.path.join(csv_directory, "FinalCOG_QC_Combined.csv"))

# Check if any files were found
if not cog_files:
    print(f"No FinalCOG_combined_*.csv files found in {csv_directory}")
    exit(1)

# Load and combine all FinalCOG files
cog_dfs = []
for file in cog_files:
    try:
        df = pd.read_csv(file)
        required_columns = ['FF ID', 'Decoder Lat', 'Decoder Lon']
        if all(col in df.columns for col in required_columns):
            cog_dfs.append(df[required_columns])
        else:
            missing_cols = [col for col in required_columns if col not in df.columns]
            print(f"Warning: Missing columns {missing_cols} in {file}")
    except Exception as e:
        print(f"Error reading {file}: {e}")

# Concatenate all valid DataFrames
if not cog_dfs:
    print("No valid FinalCOG files with required columns found.")
    exit(1)

combined_df = pd.concat(cog_dfs, ignore_index=True)

# Remove any rows with missing or invalid lat/lon or FF ID values
combined_df = combined_df.dropna(subset=['FF ID', 'Decoder Lat', 'Decoder Lon'])
# Validate latitude and longitude ranges
combined_df = combined_df[
    (combined_df['Decoder Lat'].between(-90, 90)) &
    (combined_df['Decoder Lon'].between(-180, 180)) &
    (combined_df['Decoder Lat'].notna()) &
    (combined_df['Decoder Lon'].notna()) &
    (~combined_df['Decoder Lat'].isin([np.inf, -np.inf])) &
    (~combined_df['Decoder Lon'].isin([np.inf, -np.inf]))
    ]

if combined_df.empty:
    print("No valid trail points after coordinate validation.")
    exit(1)


# Function to sanitize FF ID for safe filenames
def sanitize_filename(ffid):
    ffid_str = str(ffid)
    ffid_clean = re.sub(r'[^\w\-]', '_', ffid_str)
    if ffid_clean and (ffid_clean[0].isdigit() or ffid_clean[0] == '_'):
        ffid_clean = f"{ffid_clean}"
    return ffid_clean


# Apply sanitization to FF ID
combined_df['FF ID'] = combined_df['FF ID'].apply(sanitize_filename)

# Check for duplicate FF ID values
if combined_df['FF ID'].duplicated().any():
    print("Warning: Duplicate 'FF ID' values detected. This may cause image files to be overwritten.")
    print(f"Duplicate FF IDs: {combined_df[combined_df['FF ID'].duplicated()]['FF ID'].tolist()}")

# Create a GeoDataFrame with Point geometries for trail points
geometry = [Point(lon, lat) for lat, lon in zip(combined_df['Decoder Lat'], combined_df['Decoder Lon'])]
gdf = gpd.GeoDataFrame(combined_df, geometry=geometry, crs="EPSG:4326")

# Create a GeoDataFrame for towns
# towns_data = {
#     'Town': ['Condobolin', 'Parkes', 'Orange', 'Bathurst'],
#     'Decoder Lat': [-33.0888, -33.1372, -33.2833, -33.4166],
#     'Decoder Lon': [147.1512, 148.1759, 149.1000, 149.5806]
# }

towns_data = {
    'Town': ['Nyngan', 'Nevertire', 'Warren', 'Gilgandra'],
    'Decoder Lat': [-31.56088, -31.83722, -31.70056, -31.69523],
    'Decoder Lon': [147.18815, 147.71667, 147.83639, 148.65584]
}


towns_df = pd.DataFrame(towns_data)
# Validate town coordinates
towns_df = towns_df[
    (towns_df['Decoder Lat'].between(-90, 90)) &
    (towns_df['Decoder Lon'].between(-180, 180)) &
    (towns_df['Decoder Lat'].notna()) &
    (towns_df['Decoder Lon'].notna()) &
    (~towns_df['Decoder Lat'].isin([np.inf, -np.inf])) &
    (~towns_df['Decoder Lon'].isin([np.inf, -np.inf]))
    ]

if towns_df.empty:
    print("No valid town coordinates after validation.")
    exit(1)

towns_geometry = [Point(lon, lat) for lat, lon in zip(towns_df['Decoder Lon'], towns_df['Decoder Lat'])]
towns_gdf = gpd.GeoDataFrame(towns_df, geometry=towns_geometry, crs="EPSG:4326")

# Calculate the fixed extent for trail images based on trail points and towns
all_points = pd.concat([
    gdf[['Decoder Lon', 'Decoder Lat']],
    towns_df[['Decoder Lon', 'Decoder Lat']]
], ignore_index=True)
min_lon, max_lon = all_points['Decoder Lon'].min(), all_points['Decoder Lon'].max()
min_lat, max_lat = all_points['Decoder Lat'].min(), all_points['Decoder Lat'].max()
lon_range = max_lon - min_lon
lat_range = max_lat - min_lat

# Calculate 10 km buffer in degrees
# Latitude: 1 degree ≈ 111 km
lat_buffer_deg = 10 / 111  # ≈ 0.09009 degrees
# Longitude: 1 degree ≈ 111 * cos(lat) km, use mean latitude
mean_lat = (min_lat + max_lat) / 2
lon_km_per_degree = 111 * np.cos(np.radians(mean_lat))  # km per degree of longitude
lon_buffer_deg = 10 / lon_km_per_degree  # degrees for 10 km

# Apply buffer to longitude and latitude ranges
lon_extent = lon_range + 2 * lon_buffer_deg  # Buffer on both sides
lat_extent = lat_range + 2 * lat_buffer_deg  # Buffer on both sides

# Adjust for 1600:200 aspect ratio (8:1)
aspect_ratio = 1600 / 200  # Desired pixel width / height
mid_lon = (min_lon + max_lon) / 2
mid_lat = (min_lat + max_lat) / 2
# Use the larger of lon_extent or lat_extent * aspect_ratio to ensure all points fit
if lon_extent < lat_extent * aspect_ratio:
    lon_extent = lat_extent * aspect_ratio  # Widen longitude to match aspect ratio
else:
    lat_extent = lon_extent / aspect_ratio  # Narrow latitude to match aspect ratio

# Define the extent
trail_xlim = (mid_lon - lon_extent / 2, mid_lon + lon_extent / 2)
trail_ylim = (mid_lat - lat_extent / 2, mid_lat + lat_extent / 2)

# Validate extent
if not (np.isfinite(trail_xlim[0]) and np.isfinite(trail_xlim[1]) and
        np.isfinite(trail_ylim[0]) and np.isfinite(trail_ylim[1])):
    print("Invalid extent calculated:", trail_xlim, trail_ylim)
    exit(1)

if lon_extent == 0 or lat_extent == 0:
    print("Extent is zero, cannot generate images:", lon_extent, lat_extent)
    exit(1)

print(f"Calculated extent: xlim={trail_xlim}, ylim={trail_ylim}")
print(f"Buffer applied: {lat_buffer_deg:.5f} degrees latitude, {lon_buffer_deg:.5f} degrees longitude")


# Function to calculate Haversine distance between two points (in km)
def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth's radius in km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


# Calculate cumulative distances for the trail
distances = [0]  # First point has zero distance
for i in range(1, len(gdf)):
    dist = haversine(
        gdf['Decoder Lat'].iloc[i - 1], gdf['Decoder Lon'].iloc[i - 1],
        gdf['Decoder Lat'].iloc[i], gdf['Decoder Lon'].iloc[i]
    )
    distances.append(distances[-1] + dist)

# Pre-fetch the satellite imagery for the trail extent once
temp_imagery_file = "temp_trail_imagery.png"
try:
    # Set figure size for 1600x200 pixels at 100 DPI
    fig, ax = plt.subplots(figsize=(16, 2), dpi=100)
    ax.set_xlim(trail_xlim)
    ax.set_ylim(trail_ylim)
    ax.set_aspect('equal')  # Ensure geographic coordinates are scaled correctly
    # Remove all margins and padding
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    # Fetch imagery with a higher zoom level to ensure coverage
    ctx.add_basemap(ax, crs="EPSG:4326", source=ctx.providers.Esri.WorldImagery, zoom='auto')
    plt.axis('off')
    plt.savefig(temp_imagery_file, dpi=100, bbox_inches='tight', pad_inches=0, facecolor='none', transparent=True)
    plt.close(fig)
    print(f"Pre-fetched trail imagery saved to: {temp_imagery_file}")
except Exception as e:
    print(f"Error pre-fetching trail imagery: {e}")
    exit(1)

# Verify that the imagery file exists
if not os.path.exists(temp_imagery_file):
    print(f"Pre-fetched imagery file not found: {temp_imagery_file}")
    exit(1)


# Function to crop the image (bottom and optionally top)
def crop_image(input_path, crop_bottom_fraction=0.1, crop_top_fraction=0.0):
    try:
        img = Image.open(input_path)
        width, height = img.size
        crop_bottom_height = int(height * crop_bottom_fraction)
        crop_top_height = int(height * crop_top_fraction)
        cropped_img = img.crop((0, crop_top_height, width, height - crop_bottom_height))
        cropped_img.save(input_path)
    except Exception as e:
        print(f"Error cropping image {input_path}: {e}")


# Worker function for generating a single trail image
def generate_trail_image(args, gdf, towns_gdf, distances, trail_xlim, trail_ylim, temp_imagery_file, trail_folder):
    idx, row = args
    ffid = row['FF ID']
    trail_output_file = os.path.join(trail_folder, f'{ffid}.png')
    if os.path.exists(trail_output_file):
        print(f"Skipping trail image for FF ID {ffid}: File already exists at {trail_output_file}")
        return 0  # Return 0 to indicate no image was generated
    else:
        # Set figure size for 1600x200 pixels at 100 DPI
        fig, ax = plt.subplots(figsize=(16, 2), dpi=100)
        # Remove all margins and padding
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        trail_points = gdf.iloc[:idx + 1]
        # Plot trail points
        trail_points.plot(ax=ax, color='yellow', marker='o', markersize=20, aspect='equal')
        # Plot towns with red triangles
        towns_gdf.plot(ax=ax, color='red', marker='^', markersize=50, aspect='equal')
        # Plot towns with blue circles
        towns_gdf.plot(ax=ax, color='blue', marker='o', markersize=30, aspect='equal')
        # Add town labels without background
        for _, town in towns_gdf.iterrows():
            ax.text(
                town['Decoder Lon'],
                town['Decoder Lat'] + (trail_ylim[1] - trail_ylim[0]) * 0.15,  # Adjusted offset
                town['Town'],
                fontsize=12,  # 50% larger than 8
                color='white',
                ha='center'
            )

        ax.set_xlim(trail_xlim)
        ax.set_ylim(trail_ylim)
        ax.set_aspect('equal')  # Ensure geographic coordinates are scaled correctly

        # Add pre-fetched imagery
        img = mpimg.imread(temp_imagery_file)
        ax.imshow(img, extent=[trail_xlim[0], trail_xlim[1], trail_ylim[0], trail_ylim[1]])

        # Add total distance text (black on white)
        total_distance = distances[idx]
        distance_text = f"Total Distance: {total_distance:.2f} km"
        ax.text(
            trail_xlim[0] + (trail_xlim[1] - trail_xlim[0]) * 0.05,  # 5% from left
            trail_ylim[1] - (trail_ylim[1] - trail_ylim[0]) * 0.05,  # 5% from top
            distance_text,
            fontsize=12,
            color='black',
            bbox=dict(facecolor='white', alpha=1.0, edgecolor='none')
        )

        # Remove axes, ticks, and borders
        plt.axis('off')

        # Save the trail image
        plt.savefig(trail_output_file, dpi=100, bbox_inches='tight', pad_inches=0, facecolor='none', transparent=True)
        plt.close(fig)

        # Crop the bottom of the image (and optionally top if needed)
        crop_image(trail_output_file, crop_bottom_fraction=0.1, crop_top_fraction=0.0)
        print(f"Saved and cropped trail image: {trail_output_file}")
        return 1  # Return 1 to indicate an image was generated


if __name__ == '__main__':
    # Set up multiprocessing pool
    num_processes = min(multiprocessing.cpu_count(), 4)  # Use up to 4 processes
    print(f"Using {num_processes} processes for image generation")

    # Prepare arguments for worker function
    args_list = [(idx, row) for idx, row in gdf.iterrows()]

    # Create partial function with shared data
    worker_func = partial(
        generate_trail_image,
        gdf=gdf,
        towns_gdf=towns_gdf,
        distances=distances,
        trail_xlim=trail_xlim,
        trail_ylim=trail_ylim,
        temp_imagery_file=temp_imagery_file,
        trail_folder=trail_folder
    )

    # Run multiprocessing pool
    with multiprocessing.Pool(processes=num_processes) as pool:
        results = pool.map(worker_func, args_list)

    # Count the number of images generated
    trail_images_generated = sum(results)

    # Clean up the temporary imagery file
    try:
        os.remove(temp_imagery_file)
        print(f"Removed temporary imagery file: {temp_imagery_file}")
    except Exception as e:
        print(f"Error removing temporary imagery file: {e}")

    print(f"Generated {trail_images_generated} trail images in {os.path.join(script_working_dir, trail_folder)}")