<div align="center">

# 🌫️ Denoising Diffusion Model on MNIST

**Training a U-Net DDPM on full MNIST (10 epochs, 1000 noise steps) and comparing epoch-1 vs epoch-10 samples.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white) ![Intro to Deep Learning](https://img.shields.io/badge/Intro%20to%20Deep%20Learning-8250df?style=for-the-badge) ![2026](https://img.shields.io/badge/2026-2ea44f?style=for-the-badge)

</div>

---

## 📖 Overview

A denoising diffusion probabilistic model (DDPM) trained from scratch on the full 60k-image MNIST training set. The model and noise schedule follow Muhammad Ardi Putra's article *"The Art of Noise"* (Towards Data Science, 2025); I trained it locally on an RTX 3050 Ti, saved checkpoints after epoch 1 and epoch 10, and compared both with exactly the same sampling noise.

## 🖼️ Screenshots

<p align="center">
  <img src="figures/figure2_checkpoint_comparison.png" width="48%">
  <img src="figures/figure3_denoising_sequence.png" width="48%">
</p>

## ✨ Features

- U-Net noise predictor, MSE loss, Adam (lr 1e-3), 1000 steps with a linear β schedule 1e-4 → 0.02
- Fixed seeds (training 55, sampling 56) so every figure is reproducible
- Figure 1 – training loss · Figure 2 – 4×4 sample grids from epoch 1 vs epoch 10 · Figure 3 – denoising sequence at t = 900 → 0
- Training loss 0.0387 → 0.0254 in a single 38-minute run

## 🚀 Getting Started

```bash
pip install torch torchvision matplotlib
jupyter notebook 2021221055_Diffusion.ipynb
```

## 📁 Project Structure

```text
ddpm-diffusion-mnist/
├── figures/
├── 2021221055_Diffusion.ipynb
└── README.txt
```

## 🎓 Context

Individual homework — BLM22438E Introduction to Deep Learning, Fatih Sultan Mehmet Vakıf University, December 2026.
Model code: [Muhammad Ardi Putra – The Art of Noise](https://github.com/MuhammadArdiPutra/medium_articles). The training run, checkpoints, figures and analysis are mine.

---

<div align="center">

Made by **[Yunus Emre Coşkun](https://github.com/yunusemrecskn)** · Computer Engineering @ Fatih Sultan Mehmet Vakıf University

</div>
