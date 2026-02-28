import os
import time
import torch
import numpy as np
from PIL import Image
from glob import glob
from ntpath import basename
from os.path import join
from torchvision.utils import save_image
import torchvision.transforms as transforms

# Define model architecture (Make sure GeneratorFunieGAN is defined or imported)
# Set directories and paths
data_dir = "/content/drive/MyDrive/test/A"#change this test path
sample_dir = "/content/output"
model_path = "/content/generator.pth"#change this to uploaded generator

# Ensure output directory exists
os.makedirs(sample_dir, exist_ok=True)

# Check if CUDA is available, set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model architecture and weights
model = GeneratorFunieGAN().to(device)
model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
model.eval()  # Set model to evaluation mode
print(f"Loaded model from {model_path} on {device}")

# Image preprocessing pipeline
img_width, img_height, channels = 256, 256, 3
transform = transforms.Compose([
    transforms.Resize((img_height, img_width), Image.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

# Test loop
times = []
test_files = sorted(glob(join(data_dir, "*.jpg")) + glob(join(data_dir, "*.png")))  # Filter for image files only
for path in test_files:
    # Open and preprocess image
    inp_img = transform(Image.open(path)).to(device)
    inp_img = inp_img.unsqueeze(0)  # Add batch dimension

    # Generate enhanced image
    start_time = time.time()
    gen_img = model(inp_img)
    times.append(time.time() - start_time)

    # Concatenate input and output images and save
    img_sample = torch.cat((inp_img.data, gen_img.data), -1)
    save_image(img_sample, join(sample_dir, basename(path)), normalize=True)
    print(f"Tested: {path}")

# Calculate and print runtime statistics
if len(times) > 1:
    print(f"\nTotal samples: {len(test_files)}")
    total_time, avg_time = np.sum(times), np.mean(times)
    print(f"Time taken: {total_time:.2f} sec at {1. / avg_time:.3f} fps")
    print(f"Saved generated images in {sample_dir}\n")
