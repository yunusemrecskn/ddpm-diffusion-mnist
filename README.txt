DIFFUSION MODEL HOMEWORK - SEN22438E Introduction to Deep Learning
====================================================================

Name          : Yunus Emre Coskun
Student ID    : 2021221055
Training seed : 55  (the last two digits of my student ID)
Sampling seed : 56  (training seed + 1)

In this homework I trained the U-Net diffusion model from the article below on the full MNIST
training set for 10 epochs. I then compared the checkpoints saved after epoch 1 and epoch 10, using
exactly the same sampling noise for both.

Source: Muhammad Ardi Putra, "Diffusion Model Paper Walkthrough: The Art of Noise",
        Towards Data Science, 2 April 2025. https://towardsdatascience.com/the-art-of-noise/
        Code: the notebook linked at the end of the article
        https://github.com/MuhammadArdiPutra/medium_articles/blob/main/The%20Art%20of%20Noise.ipynb


1. FILES IN THIS FOLDER
-----------------------
2021221055_Diffusion.ipynb
    My executed notebook with all outputs saved. Contents, from top to bottom:
    - name, student ID, date, both seeds, source citation
    - "Changes made" and "Assistance" sections
    - environment (GPU name, Python / PyTorch / torchvision versions) and all settings
    - the article's model code, the training log (one line per epoch) and the timings
    - Figure 1 (training loss), Figure 2 (epoch 1 vs epoch 10), Figure 3 (denoising sequence)
    - the sampling times, a reload check of epoch_10.pt and my answers to the five questions

checkpoints/epoch_10.pt
    The model after epoch 10. It stores the model weights (model_state_dict), the completed epoch (10),
    the model settings, the training seed (55), the sampling seed (56) and the loss and time of
    every epoch.

README.txt
    This file.

As the instructions require, I did NOT include the MNIST data, the installed libraries or
epoch_01.pt. I kept the epoch 1 checkpoint on my computer and used it only for Figure 2.


2. HOW I RAN THE EXPERIMENT
---------------------------
Hardware   : NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB), on my own laptop (Windows 11).
             I ran the notebook locally in VS Code / Jupyter instead of Google Colab.
Software   : Python 3.14.10, PyTorch 2.11.0 (CUDA 12.8), torchvision 0.26.0
Settings   : full MNIST training set (60,000 images, 28x28), article U-Net with time embeddings,
             MSE loss, 10 epochs, batch size 2, Adam, learning rate 0.001,
             1,000 timesteps, beta from 0.0001 to 0.02.
Training   : I trained once, from a newly initialised model, for 10 epochs (30,000 updates per epoch).
             Total training time: 2297.8 s (38.3 min); 225.1-246.1 s per epoch (mean 229.8 s).
             The MNIST download and setup are not included in these times.
Sampling   : 64 images per checkpoint with 1,000 reverse steps, both started from seed 56.
             Epoch 1: 12.8 s, epoch 10: 12.7 s.
             Reloading epoch_10.pt and sampling again gave exactly the same images.


3. INTERRUPTIONS AND INCOMPLETE ITEMS
-------------------------------------
Interruptions    : None. The training ran once without stopping and no epoch was repeated.
                   Before the full run, I tested the notebook once on a small 3,000-image subset
                   to make sure every cell works. That test is not part of the reported results.
Incomplete items : None.


4. HOW TO GENERATE IMAGES WITHOUT TRAINING
------------------------------------------
You need Python 3 with torch, torchvision, numpy, matplotlib and tqdm, and a CUDA GPU
(on Colab: Runtime > Change runtime type > GPU). Keep the notebook and the "checkpoints" folder
in the same place.

Step 1. Open 2021221055_Diffusion.ipynb.
Step 2. Find the line  RUN_TRAINING = True  (at the start of section "2-4 Training") and
        change it to    RUN_TRAINING = False.  Training will then be skipped.
Step 3. Run the cells from the top down to the first cell of section 5 (the one that defines
        load_checkpoint_model() and generate()). The MNIST cell downloads the data if it is missing.
        Stop there: the next cell also needs epoch_01.pt, which is not submitted.
Step 4. Add a new cell, paste the code below and run it. It loads epoch_10.pt into a new U-Net,
        switches it to eval mode and generates 64 images with seed 56 (about 15 s on a GPU).

    model, meta = load_checkpoint_model("checkpoints/epoch_10.pt")
    samples, _, _, seconds = generate(model, SAMPLE_SEED)
    fig, axes = plt.subplots(4, 4, figsize=(5, 5))
    for k, ax in enumerate(axes.flat):
        ax.imshow(samples[k].squeeze().numpy(), cmap="gray", vmin=-1, vmax=1)
        ax.set_title(k + 1)
        ax.axis("off")
    plt.show()

The result shows the first 16 images. They should be the same as the epoch 10 grid in Figure 2.
