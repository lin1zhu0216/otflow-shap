import numpy as np
from PIL import Image
import os

# Input image path
input_path = "/work3/s232291/Diffushap/data/CUB50_test/gt/Black_Footed_Albatross_0063_796141.png"
# Output directory
output_dir = "/work3/s232291/Diffushap/data/CUB50_test/gaussian_ref"

# Create output directory if not exists
os.makedirs(output_dir, exist_ok=True)

# Read image
img = Image.open(input_path)
img_array = np.array(img).astype(np.float32)

# Noise levels
noise_levels = [0.10, 0.20, 0.50]  # 10%, 20%, 50%

for noise_level in noise_levels:
    # Generate Gaussian white noise
    # Noise std = noise_level * 255 (assuming image is in [0, 255] range)
    noise = np.random.normal(0, noise_level * 255, img_array.shape)

    # Add noise
    noisy_img = img_array + noise

    # Clip to valid range [0, 255]
    noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)

    # Save image
    output_filename = f"Black_Footed_Albatross_0063_796141_noise_{int(noise_level*100)}pct.png"
    output_path = os.path.join(output_dir, output_filename)

    Image.fromarray(noisy_img).save(output_path)
    print(f"Saved: {output_path}")

print("All noisy images generated successfully!")
