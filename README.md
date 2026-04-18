#  Blur Image Enhancement using Residual CNN

A deep learning pipeline that restores sharpness in blurred images using a custom Residual Convolutional Neural Network (ResNet-style), with post-processing for brightness and sharpness enhancement. Built and trained end-to-end in Google Colab.

---

##  Overview

This project tackles the problem of **image deblurring** — recovering a clean, sharp image from a blurred input. The approach involves:

1. Synthetically blurring sharp images using Gaussian blur
2. Training a lightweight **Residual CNN** to learn the blurred → sharp mapping
3. Applying post-processing (gamma correction + sharpening kernel) to refine the output

---

##  Model Architecture

The model is a **custom Residual CNN** built with Keras:

| Component | Details |
|---|---|
| Input | 128 × 128 × 3 (RGB image) |
| Entry Conv Layer | Conv2D (64 filters, 3×3, ReLU) |
| Residual Blocks | 4 blocks × [Conv2D → BatchNorm → ReLU → Conv2D → BatchNorm → Add] |
| Output Layer | Conv2D (3 filters, 3×3, Sigmoid) |
| Loss Function | Mean Squared Error (MSE) |
| Optimizer | Adam |

**Residual connections** allow the model to learn the *difference* (residual) between the blurred and sharp image, making convergence faster and more stable.

---

##  Pipeline

```
Input ZIP (sharp images)
        ↓
  Load & Resize to 128×128
        ↓
  Normalize (÷ 255)
        ↓
  Apply Gaussian Blur (7×7 kernel) → Synthetic blurred dataset
        ↓
  Train Residual CNN (15 epochs, batch size 2)
        ↓
  Predict: blurred → deblurred
        ↓
  Post-processing: Gamma Correction (γ=1.2) + Soft Sharpening Kernel
        ↓
  Final Enhanced Output
```

---

##  Project Structure

```
blur_image_enhancement/
│
├── blur_image_enhancement.ipynb   # Main Colab notebook
└── README.md                      # Project documentation
```

> **Note:** The dataset (images ZIP) is uploaded manually during runtime in Google Colab. No static dataset is bundled.

---

##  Getting Started

### Prerequisites

- Python 3.x
- Google Colab (recommended) or a local environment with GPU support

### Dependencies

```bash
pip install matplotlib opencv-python numpy tensorflow
```

### Running the Notebook

1. Open `blur_image_enhancement.ipynb` in Google Colab
2. Run **Cell 1** to install dependencies
3. Run **Cell 2** — upload your ZIP file containing sharp `.jpg` / `.jpeg` / `.png` images when prompted
4. Run all remaining cells sequentially

> The notebook will auto-extract the ZIP, load images, generate blurred versions, train the model, and display results.

---

##  Results

After training, the notebook displays a **side-by-side comparison** for 5 sample images:

| Blurred Input | Deblurred Output | Final (Bright + Sharp) |
|:---:|:---:|:---:|
| Gaussian blurred (7×7) | ResNet CNN prediction | Gamma + kernel refined |

The model trained on **36 images** for **15 epochs** and achieved progressively lower MSE loss across training.

---

##  Post-Processing Details

After the CNN predicts the deblurred image, two additional enhancement steps are applied:

**1. Gamma Correction** — brightens the image slightly
```python
gamma = 1.2   # Values between 1.1–1.3 recommended
```

**2. Soft Sharpening Kernel** — enhances edges without over-sharpening
```
[[ 0,   -0.5,  0  ],
 [-0.5,  3,   -0.5],
 [ 0,   -0.5,  0  ]]
```

---

## Training Details

| Parameter | Value |
|---|---|
| Dataset size | 36 images |
| Image size | 128 × 128 × 3 |
| Blur type | Gaussian (7×7 kernel) |
| Epochs | 15 |
| Batch size | 2 |
| Loss | MSE |
| Optimizer | Adam |

---

## Tech Stack

- **Deep Learning:** TensorFlow / Keras
- **Image Processing:** OpenCV (cv2)
- **Visualization:** Matplotlib
- **Numerical Computing:** NumPy
- **Environment:** Google Colab

---

##  Future Improvements

- [ ] Train on larger datasets (e.g., BSD500, DIV2K) for better generalization
- [ ] Experiment with **SSIM loss** or **perceptual loss** for visual quality
- [ ] Add support for **motion blur** and **noise removal**
- [ ] Explore deeper architectures like **U-Net** or **DNCNN**
- [ ] Export the trained model (`.h5` / `TFLite`) for deployment on edge devices

---

##  Author

**Vishnupriya**  
B.Tech Electronics and Communication Engineering  
Mahatma Gandhi Institute of Technology (MGIT), Hyderabad

---

##  License

This project is for academic and educational purposes.
