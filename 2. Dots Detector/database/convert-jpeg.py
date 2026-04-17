import os
from pathlib import Path
from PIL import Image
from pillow_heif import register_heif_opener

# Enable HEIC support in Pillow
register_heif_opener()

# --- Base directory ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Input and output folders
input_dir = Path(os.path.join(BASE_DIR, "imgs_heic"))
output_dir = Path(os.path.join(BASE_DIR, "imgs_jpeg"))
output_dir.mkdir(exist_ok=True)

for heic_file in input_dir.glob("*.[hH][eE][iI][cC]"):
    try:
        with Image.open(heic_file) as img:
            rgb_img = img.convert("RGB")
            output_file = output_dir / f"{heic_file.stem}.jpeg"
            rgb_img.save(output_file, "JPEG", quality=95)

        print(f"Converted: {heic_file.name} -> {output_file.name}")
    except Exception as e:
        print(f"Failed to convert {heic_file.name}: {e}")