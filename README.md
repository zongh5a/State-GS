# State-GS: Adaptive Gaussian Splatting Optimization with State-Aware Feedback

![License](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C.svg)

![State-GS Model Architecture](assets/model.jpg "State-GS Model")

## 🌟 Overview

> The emergence of 3D Gaussian Splatting (3DGS) has revolutionized novel view synthesis. However, its performance remains constrained by heuristic densification strategies, which tend to result in suboptimal Gaussian distributions and artifacts in under-reconstructed regions. To address these issues, we propose State-GS, an adaptive Gaussian optimization framework driven by state-aware feedback. Specifically, we design a fine-grained state perception mechanism that categorizes Gaussian primitives into four distinct states, namely Converged, Active, Exploratory, and Redundant, based on their opacity and positional gradients. Furthermore, we establish a closed-loop state awareness and feedback regulation mechanism to facilitate the dynamic scheduling and recycling of Gaussian primitives. This method autonomously relocates non-contributing Gaussians to hard-to-reconstruct regions, which enhances local sampling density to overcome optimization bottlenecks and mitigates under-reconstruction artifacts, thereby enhancing scene integrity and fine-detail reconstruction. Additionally, enabled by the feedback regulation mechanism, our approach adaptively determines the appropriate number of Gaussians required for scene representation. Extensive experiments on multiple benchmark datasets demonstrate that our method achieves state-of-the-art rendering performance, notably achieving the highest SSIM scores across all evaluated scenes, validating its superior structural preservation capabilities.

### Key Features
* We propose State-GS, a closed-loop feedback optimization framework that refines the densification process by substituting fixed heuristic rules with an autonomous regulation strategy, ensuring robust convergence toward high-fidelity representations.
* We establish a fine-grained state perception mechanism by categorizing primitives into four distinct states, utilizing positional gradients and opacity as feedback signals for real-time status assessment.
* We implement a dynamic regulation strategy that proactively relocates ineffective Gaussians to reconstruction blind spots, thereby enhancing scene integrity and determining the appropriate number of primitives.

---

## ⚙️ Setup & Installation

### Prerequisites
* **CUDA:** 12.9
* **Python:** 3.10
* **PyTorch:** 2.8.0+cu128

### Installation Steps

```bash
pip install -r requirements.txt
pip install lib3rd/simple-knn
pip install lib3rd/fused-ssim
pip install lib3rd/diff-gaussian-rasterization
```

---

## 📂 Data Preparation

Depending on your data source, please format your directories as follows:

### 1. Custom Uncalibrated Images
If you collected your own images and need to run COLMAP first, place them in an `input` folder inside your dataset directory:
```text
<dataset_location>
 └── input
     ├── <image_0>
     ├── <image_1>
     └── ...
```

### 2. Pre-processed COLMAP Dataset
If you already have a calibrated dataset (e.g., processed via COLMAP), structure it like this:
```text
<dataset_location>
 ├── images
 │   ├── <image_0>
 │   ├── <image_1>
 │   └── ...
 └── sparse
     └── 0
         ├── cameras.bin
         ├── images.bin
         └── points3D.bin
```

---

## 🚀 Usage

You can run the pipeline using either `run.py` (for single datasets) or `run_all_dataset.py` (for batch processing). 

### Basic Commands
```bash
python run.py -s <path_to_dataset> [options]    
python run_all_dataset.py [options]    
```

### Command-Line Arguments

| Argument | Description |
| :---: | :--- |
| `-s` | Path to the source dataset (either a pre-processed COLMAP directory or custom raw images). |
| `-i` | Specifies the target GPU ID for computation. |
| `-c` | Executes COLMAP to extract camera poses and generate a sparse point cloud *(custom datasets only)*. |
| `-g` | Initiates the Gaussian model training process. |
| `-m` | Evaluates the trained Gaussian model. |

> **💡 Tip:** Advanced hyperparameters and detailed training configurations can be customized within the `args/` directory.

### Examples

**For a Single Custom Dataset:**
```bash
# 1. Run COLMAP to extract camera poses
python run.py -s <path_to_dataset> -c

# 2. Train the Gaussian model
python run.py -s <path_to_dataset> -g

# 3. Evaluate the trained model
python run.py -s <path_to_dataset> -m
```

**For Standard Benchmark Datasets:**
*(e.g., Tanks & Temples, Deep Blending, Mip-NeRF360)*
```bash
# Train on all datasets
python run_all_dataset.py -g

# Evaluate on all datasets
python run_all_dataset.py -m
```

---

## 🙏 Acknowledgements

Our work is partially based on the following outstanding open-source projects:
* [gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)
* [3dgs-mcmc](https://github.com/ubc-vision/3dgs-mcmc)

We appreciate their contributions to the community.

---

## 📝 Citation

If you find this project useful for your research or work, please consider citing our paper:

```bibtex
@article{state-gs,
  title={},
  author={},
  journal={},
  year={}
}
```

