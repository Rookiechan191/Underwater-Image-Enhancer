# Underwater Image Enhancement using FUNIE-GAN

This project implements FUNIE-GAN, a lightweight paired Generative Adversarial Network for underwater image enhancement.  
The work began as a single Jupyter Notebook (`.ipynb`) and was later refactored into a structured Python codebase for clarity, maintainability, and reproducibility.

---

## Project Structure

```
DIP-Project/
│── README.md
│
├── src/
│   ├── commons.py
│   ├── datautils.py
│   ├── funiegan.py
│   ├── image_enhancer.py
│   ├── train_funiegan.py
│   ├── batch_infer.py              # renamed from Test_Loop.py
│
├── models/
│   └── generator.pth               # pretrained generator
│
├── notebooks/
│   └── DIPsubmission.ipynb
│
└── data/ (optional)
    ├── raw/
    └── processed/
```

---

## Dataset

This project uses the **EUVP Paired Dataset**.  
The `datautils.py` loader (`GetTrainingPairs`, `GetValImage`, etc.) expects the dataset to follow the structure below.

### Expected EUVP dataset structure

```
EUVP/
├── underwater_imagenet/
│   ├── trainA/
│   ├── trainB/
│   └── validation/
│
├── underwater_dark/
│   ├── trainA/
│   ├── trainB/
│   └── validation/
│
└── underwater_scenes/
    ├── trainA/
    ├── trainB/
    └── validation/
```

Where:
- `trainA/` = distorted underwater images  
- `trainB/` = corresponding ground-truth clean images  
- `validation/` = validation samples used during training  

The code automatically scans all three EUVP subsets.

### Download Link (EUVP Paired Dataset)

https://drive.google.com/drive/folders/14OMlMHMd1YLE3ttBw-bQQSuNuZKOcvFj?usp=sharing

---

## Results

Test images and their corresponding enhanced outputs are available here:

Google Drive – Test Images and Enhanced Results  
https://drive.google.com/drive/folders/1Y23ez6fnJbFYNzv-WZnAtkA6SFA6HUVE

This folder contains:

- **A/** – 15 original underwater test images  
- **GTR_A/** – 15 enhanced images generated using `batch_infer.py`

These samples demonstrate how FUNIE-GAN improves visibility, removes haze, and restores natural underwater colors.

---

## Dependencies

This project relies on commonly used Python libraries:

- torch  
- torchvision  
- numpy  
- pillow  
- tqdm  
- opencv-python  
- matplotlib  

Install versions compatible with your system (e.g., CUDA version if using GPU).

---

## How to Run

### Train the model

```
python src/train_funiegan.py
```

### Enhance a single image

```
python src/image_enhancer.py --input path/to/image.jpg --output enhanced.jpg
```

### Enhance a folder of images (batch inference)

`batch_infer.py` processes a directory of `.jpg`/`.png` images and saves side-by-side comparison outputs.

```
python src/batch_infer.py --input_folder data/test/A/ --output_folder results/
```

Each saved output contains:

```
input_image | enhanced_output
```

---

## Model Overview

### Generator
- U-Net architecture  
- Encoder → bottleneck → decoder  
- Skip connections for preserving spatial details  

### Discriminator
- PatchGAN architecture  
- Operates on overlapping patches (70×70)  
- Evaluates local realism  

### Loss Functions
- Adversarial Loss (MSE)  
- L1 Reconstruction Loss  
- Content Loss (VGG19 feature-based)  

---

## Results Summary

The model significantly improves underwater images by:

- Enhancing visibility  
- Improving contrast  
- Correcting color distortion  
- Reducing haze  
- Restoring fine details  

More examples are available in the linked results folder.

---

## Reference

"Underwater Image Enhancement Using Deep Transfer Learning"  
Yunfeng Zhang, Qun Jiang, Peide Liu, Shanshan Gao, Xiao Pan, Caiming Zhang

---

## Author

Harshith Mettela

---

## Notes

- The project originated as a `.ipynb` notebook and was later rewritten into a modular Python implementation.  
- The notebook is preserved for visualization and demonstration.  
- `batch_infer.py` performs folder-level inference for enhanced outputs.
