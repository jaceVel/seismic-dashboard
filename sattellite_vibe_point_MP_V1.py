import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import geopandas as gpd
import contextily as ctx
from shapely.geometry import Point
from PIL import Image

# Define paths
script_working_dir = r"C:\Users\jstep\OneDrive\Desktop\Python 2025\neils_vib_qc"
csv_path = r"C:\Users\jstep\OneDrive\Desktop\Python 2025\neils_vib_qc\PSS_QC_2025_08_28_08_25_32.csv"
image_path = r"C:\Users\jstep\OneDrive\Desktop\Python 2025\neils_vib_qc\seismic_vibe_map.png"

# Change to the script's working directory
try:
    os.chdir(script_working_dir)
except FileNotFoundError:
    print(f"Script working directory not found: {script_working_dir}")
    exit(1)

# Read the CSV file
try:
    df = pd.read_csv(csv_path)
except Exception as e:
    print(f"Error reading {csv_path}: {e}")
    exit(1)

# Check for required columns
required_columns = ['Station', 'Lat', 'Lon']
if not all(col in df.columns for col in required_columns):
    missing_cols = [col for col in required_columns if col not in df.columns]
    print(f"Missing columns {missing_cols} in {csv_path}")
    exit(1)

# Remove rows with missing Lat, Lon, or Station values
df = df.dropna(subset=['Station', 'Lat', 'Lon'])

# Create a GeoDataFrame with Point geometries
geometry = [Point(lon, lat) for lat, lon in zip(df['Lat'], df['Lon'])]
gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")

# Convert to Web Mercator for contextily
gdf = gdf.to_crs(epsg=3857)

# Function to crop the bottom portion of an image
def crop_image(input_path, crop_fraction=0.1):
    try:
        img = Image.open(input_path)
        width, height = img.size
        crop_height = int(height * crop_fraction)
        cropped_img = img.crop((0, 0, width, height - crop_height))
        cropped_img.save(input_path)
        print(f"Cropped image: {input_path}")
        return True
    except Exception as e:
        print(f"Error cropping image {input_path}: {e}")
        return False

# Create a single plot with all points
try:
    fig, ax = plt.subplots(figsize=(10, 10))
    gdf.plot(ax=ax, color='red', markersize=50, alpha=0.6)

    # Calculate bounds for the plot (with some padding)
    bounds = gdf.total_bounds  # [minx, miny, maxx, maxy] in EPSG:3857
    padding = (bounds[2] - bounds[0]) * 0.1  # 10% padding
    ax.set_xlim(bounds[0] - padding, bounds[2] + padding)
    ax.set_ylim(bounds[1] - padding, bounds[3] + padding)

    # Add satellite imagery
    try:
        ctx.add_basemap(ax, crs=gdf.crs.to_string(), source=ctx.providers.Esri.WorldImagery)
    except Exception as e:
        print(f"Error adding basemap: {e}")
        plt.close(fig)
        exit(1)

    # Remove axes, ticks, and borders
    plt.axis('off')

    # Save the plot
    plt.savefig(image_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    print(f"Saved image: {image_path}")

    # Crop the bottom of the image
    crop_image(image_path)

except Exception as e:
    print(f"Error generating image: {e}")
    plt.close(fig)
    exit(1)