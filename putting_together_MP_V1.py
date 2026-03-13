from PIL import Image, ImageDraw, ImageFont
import os
import multiprocessing
import copy

# --- Control Section: Easily adjust image sizes and absolute positions ---
controls = {
    # Image configurations: size (width, height) and absolute position (x, y in pixels)
    # Note: Size specifies exact width and height; images are resized to match exactly,
    # which may distort if the source image's aspect ratio differs.
    "images": {
        "ffid_info_images": {
            "size": (360, 360),  # Exact width, height
            "x": 20,  # Absolute x-coordinate for top-left of bordered image
            "y": 49  # Absolute y-coordinate for top-left of bordered image
        },
        "satellite_images": {
            "size": (360, 360),
            "x": 394,
            "y": 49
        },
        "VSS_images": {
            "size": (360, 360),
            "x": 20,
            "y": 415
        },
        "segy_images": {
            "size": (360, 360),
            "x": 394,
            "y": 415
        },
        "stack_images": {
            "size": (900, 720),  # Exact width, height; height increased to 720
            "x": 768,
            "y": 49
        },
        "trail_images": {
            "size": (0, 150),  # Width = 0 to auto-span canvas; height is exact
            "x": 20,
            "y": 789
        }
    },
    # Layout parameters
    "layout": {
        "canvas_size": (0, 0),  # Width, height; set to (0, 0) to auto-calculate
        "border_width": 5,  # Green border around entire image
        "outer_margin": 5,  # White margin outside green border
        "image_border_width": 2,  # Thin green border around each image
        "main_title_font_size": 24,  # Font size for main title
        "main_title_margin": 10,  # Space below main title
        "max_screen_size": (1920, 1080)  # Maximum canvas size
    },
    # Styling
    "styling": {
        "image_border_color": (0, 255, 0),  # Green border for images
        "border_color": (0, 255, 0),  # Green border for canvas
        "background_color": (255, 255, 255),  # White background
        "title_color": (0, 0, 0),  # Black text for title
        "title_background": (255, 255, 255)  # White background for title
    }
}

# --- Folder Paths ---
folders = {
    "ffid_info_images": r"C:\Users\jstep\Desktop\Python 2025\the_dashboard\general_info\ffid_info_images",
    "satellite_images": r"C:\Users\jstep\Desktop\Python 2025\the_dashboard\sattelite\satellite_images",
    "trail_images": r"C:\Users\jstep\Desktop\Python 2025\the_dashboard\sattelite\trail_images",
    "segy_images": r"C:\Users\jstep\Desktop\Python 2025\the_dashboard\shot record\segy_images",
    "stack_images": r"C:\Users\jstep\Desktop\Python 2025\the_dashboard\stack\1_production_Weilbull\Brute Stack For Line 1_production_Weilbull",
    "VSS_images": r"C:\Users\jstep\Desktop\Python 2025\the_dashboard\VSS\VSS_Images"
}

# Output folder for combined images
output_folder = r"C:\Users\jstep\Desktop\Python 2025\the_dashboard\combined_images"

# Create output folder if it doesn't exist
if not os.path.exists(output_folder):
    os.makedirs(output_folder)


# Function to find file with given number (with or without leading zeros)
def find_file(folder_path, target):
    try:
        for file in os.listdir(folder_path):
            if file.lstrip("0").split(".")[0] == str(target):
                return os.path.join(folder_path, file)
        return None
    except FileNotFoundError:
        return None


# Function to process a single image composition
def process_image(number):
    # Make a deep copy of controls to avoid modifying the global dictionary
    local_controls = copy.deepcopy(controls)

    # Collect images for the current number
    image_paths = {}
    for folder_name, folder_path in folders.items():
        file_path = find_file(folder_path, number)
        if file_path:
            image_paths[folder_name] = file_path

    # Skip if no images are found
    if not image_paths:
        print(f"No images found for number {number}. Skipping...")
        return

    # Calculate trail image width if set to 0
    max_x = 0
    max_y = 0
    for folder_name, config in local_controls["images"].items():
        if folder_name != "trail_images":
            max_x = max(max_x, config["x"] + config["size"][0] + 2 * local_controls["layout"]["image_border_width"])
            max_y = max(max_y, config["y"] + config["size"][1] + 2 * local_controls["layout"]["image_border_width"])

    # Set trail image width to span canvas
    canvas_width_est = max_x + local_controls["layout"]["outer_margin"] + local_controls["layout"]["border_width"]
    trail_size = None
    for folder_name, config in local_controls["images"].items():
        if folder_name == "trail_images" and config["size"][0] == 0:
            trail_size = (
            canvas_width_est - 2 * local_controls["layout"]["border_width"] - 2 * local_controls["layout"][
                "outer_margin"] - 2 * local_controls["layout"]["image_border_width"], config["size"][1])
            config["size"] = trail_size
            max_y = max(max_y, config["y"] + config["size"][1] + 2 * local_controls["layout"]["image_border_width"])

    # Load images with specified sizes
    images = {}
    for folder_name, file_path in image_paths.items():
        try:
            img = Image.open(file_path)
            img = img.resize(local_controls["images"][folder_name]["size"], Image.Resampling.LANCZOS)
            images[folder_name] = img
        except Exception as e:
            print(f"Error loading {file_path} for number {number}: {e}")
            continue

    # Skip if no valid images are loaded
    if not images:
        print(f"No valid images loaded for number {number}. Skipping...")
        return

    # Estimate title height for main title
    try:
        main_font = ImageFont.truetype("arial.ttf", local_controls["layout"]["main_title_font_size"])
    except:
        main_font = ImageFont.load_default()
    main_text_bbox = main_font.getbbox("Geoscience NSW Central Lachlan 2D Seismic Survey 2025")
    main_title_height = main_text_bbox[3] - main_text_bbox[1] + local_controls["layout"]["main_title_margin"]

    # Canvas size
    canvas_width = local_controls["layout"]["canvas_size"][0]
    canvas_height = local_controls["layout"]["canvas_size"][1]
    if canvas_width == 0 or canvas_height == 0:
        canvas_width = max_x + local_controls["layout"]["outer_margin"] + local_controls["layout"]["border_width"]
        canvas_height = max_y + local_controls["layout"]["outer_margin"] + local_controls["layout"]["border_width"]

    # Ensure the canvas fits within the max screen size
    scale_factor = min(local_controls["layout"]["max_screen_size"][0] / canvas_width,
                       local_controls["layout"]["max_screen_size"][1] / canvas_height)
    if scale_factor < 1:
        canvas_width = int(canvas_width * scale_factor)
        canvas_height = int(canvas_height * scale_factor)
        for folder_name, config in local_controls["images"].items():
            config["size"] = (int(config["size"][0] * scale_factor), int(config["size"][1] * scale_factor))
            config["x"] = int(config["x"] * scale_factor)
            config["y"] = int(config["y"] * scale_factor)
        local_controls["layout"]["border_width"] = max(1, int(local_controls["layout"]["border_width"] * scale_factor))
        local_controls["layout"]["outer_margin"] = max(1, int(local_controls["layout"]["outer_margin"] * scale_factor))
        local_controls["layout"]["image_border_width"] = max(1, int(
            local_controls["layout"]["image_border_width"] * scale_factor))
        local_controls["layout"]["main_title_font_size"] = max(12, int(
            local_controls["layout"]["main_title_font_size"] * scale_factor))
        local_controls["layout"]["main_title_margin"] = max(1, int(
            local_controls["layout"]["main_title_margin"] * scale_factor))
        main_title_height = int(main_title_height * scale_factor)
        # Reload and resize images with scaled sizes
        images = {}
        for folder_name, file_path in image_paths.items():
            try:
                img = Image.open(file_path)
                img = img.resize(local_controls["images"][folder_name]["size"], Image.Resampling.LANCZOS)
                images[folder_name] = img
            except Exception as e:
                print(f"Error loading {file_path} for number {number}: {e}")
                continue
        # Reload font with scaled size
        try:
            main_font = ImageFont.truetype("arial.ttf", local_controls["layout"]["main_title_font_size"])
        except:
            main_font = ImageFont.load_default()

    # Create a new blank image
    canvas = Image.new("RGB", (int(canvas_width), int(canvas_height)), local_controls["styling"]["background_color"])
    draw = ImageDraw.Draw(canvas)

    # Add main title inside the green border
    main_title = "Geoscience NSW Central Lachlan 2D Seismic Survey 2025"
    main_text_bbox = main_font.getbbox(main_title)
    main_text_width = main_text_bbox[2] - main_text_bbox[0]
    main_text_x = (canvas_width - main_text_width) // 2
    main_text_y = local_controls["layout"]["outer_margin"] + local_controls["layout"]["border_width"]
    draw.rectangle(
        [(main_text_x - 2, main_text_y - 2),
         (main_text_x + main_text_width + 2, main_text_y + main_text_bbox[3] - main_text_bbox[1] + 2)],
        fill=local_controls["styling"]["title_background"]
    )
    draw.text((main_text_x, main_text_y), main_title, font=main_font, fill=local_controls["styling"]["title_color"])

    # Place images at absolute positions
    for folder_name, config in local_controls["images"].items():
        if folder_name in images:
            img = images[folder_name]
            x = config["x"]
            y = config["y"]

            # Create a new image with green border
            bordered_img = Image.new("RGB", (img.size[0] + 2 * local_controls["layout"]["image_border_width"],
                                             img.size[1] + 2 * local_controls["layout"]["image_border_width"]),
                                     local_controls["styling"]["background_color"])
            bordered_img.paste(img, (
            local_controls["layout"]["image_border_width"], local_controls["layout"]["image_border_width"]))
            draw_bordered = ImageDraw.Draw(bordered_img)
            draw_bordered.rectangle(
                [(0, 0), (bordered_img.size[0] - 1, bordered_img.size[1] - 1)],
                outline=local_controls["styling"]["image_border_color"],
                width=local_controls["layout"]["image_border_width"]
            )

            # Paste the bordered image at absolute position
            canvas.paste(bordered_img, (int(x), int(y)))

    # Save the combined image
    output_path = os.path.join(output_folder, f"combined_image_{number}.jpg")
    canvas.save(output_path, "JPEG")
    print(f"Combined image saved to {output_path}")


# --- Main Execution ---
if __name__ == "__main__":
    # Define the range of numbers to process
    numbers = range(7722,8262)  # Process numbers 1000 to 2000

    # Create a multiprocessing pool
    with multiprocessing.Pool(processes=None) as pool:
        # Map the process_image function to all numbers in parallel
        pool.map(process_image, numbers)