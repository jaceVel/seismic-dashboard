import cv2
import os
import glob
import subprocess
import re

# Define the folder containing the combined images
image_folder = r"C:\Users\jstep\OneDrive\Desktop\Python 2025\the_dashboard\combined_images"

# Output video file paths
output_video = os.path.join(image_folder, "Velseis_dashboard_med_res.mp4")
output_video_compressed = os.path.join(image_folder, "seismic_survey_movie_compressed.mp4")

# Video parameters
fps = 30
frame_size = (960, 540)

# Collect all image paths for numbers 1000 to 10406
image_paths = []
for number in range(17309,21285):
    image_path = os.path.join(image_folder, f"combined_image_{number}.jpg")
    if os.path.exists(image_path):
        image_paths.append(image_path)
    else:
        print(f"Image not found: {image_path}. Skipping...")

# Check if any images were found
if not image_paths:
    print("No images found in the specified folder. Exiting...")
    exit()

# Sort image paths numerically based on the number in the filename
def extract_number(path):
    # Extract the number from the filename (e.g., "combined_image_1000.jpg" -> 1000)
    match = re.search(r'combined_image_(\d+)\.jpg', os.path.basename(path))
    return int(match.group(1)) if match else 0

image_paths.sort(key=extract_number)

# Initialize video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video_writer = cv2.VideoWriter(output_video, fourcc, fps, frame_size)

# Process each image
for image_path in image_paths:
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error reading image: {image_path}. Skipping...")
        continue

    # Resize image to match frame size
    img = cv2.resize(img, frame_size, interpolation=cv2.INTER_AREA)

    # Write the image to the video
    video_writer.write(img)

# Release the video writer
video_writer.release()
print(f"Video saved to {output_video}")

# Re-encode with FFmpeg for compression
ffmpeg_command = [
    "ffmpeg", "-i", output_video, "-vcodec", "libx264", "-crf", "23", "-preset", "fast",
    "-acodec", "aac", "-b:a", "128k", output_video_compressed
]
try:
    subprocess.run(ffmpeg_command, check=True)
    print(f"Compressed video saved to {output_video_compressed}")
except subprocess.CalledProcessError as e:
    print(f"Error during FFmpeg compression: {e}")

# Verify the number of frames written
num_frames = len([img for img in image_paths if cv2.imread(img) is not None])
print(f"Video created with {num_frames} frames at {fps} fps.")