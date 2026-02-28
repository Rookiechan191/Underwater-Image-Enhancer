import os
import time
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision.utils import save_image
import torchvision.transforms as transforms

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model architecture and weights
model = GeneratorFunieGAN().to(device)
model_path = "/content/generator.pth"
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

test_image_path = "/content/l.jpg"  # Replace with your image path

# Open and preprocess the image
inp_img = transform(Image.open(test_image_path)).to(device)
inp_img = inp_img.unsqueeze(0)  # Add batch dimension

# Generate enhanced image
start_time = time.time()
gen_img = model(inp_img)
time_taken = time.time() - start_time

# Remove batch dimension for visualization
inp_img = inp_img.squeeze(0).cpu()
gen_img = gen_img.squeeze(0).cpu()

# Denormalize images to [0, 1] range for visualization
def denormalize(tensor):
    tensor = tensor * 0.5 + 0.5  # Reverse normalization
    return torch.clamp(tensor, 0, 1)

inp_img = denormalize(inp_img)
gen_img = denormalize(gen_img)

# Convert tensor to numpy for displaying with matplotlib
inp_img_np = inp_img.permute(1, 2, 0).detach().numpy()
gen_img_np = gen_img.permute(1, 2, 0).detach().numpy()

# Display input and generated images
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].imshow(inp_img_np)
axes[0].set_title("Input Image")
axes[0].axis("off")
axes[1].imshow(gen_img_np)
axes[1].set_title("Enhanced Image")
axes[1].axis("off")

plt.tight_layout()
plt.show()

# Print runtime statistics
print(f"Tested: {test_image_path}")
print(f"Time taken: {time_taken:.3f} sec")
