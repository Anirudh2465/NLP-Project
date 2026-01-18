# Latent Diffusion for Flow Simulation

This project implements a **Latent Diffusion Model (LDM)** to generate high-fidelity flow simulations (CFD) conditioned on text prompts. The pipeline consists of two stages:
1.  **GINO-VAE (Stage 1)**: Compresses unstructured mesh data into a compact latent grid using a Geometry-Informed Neural Operator with a Variational Autoencoder bottleneck.
2.  **DiT LDM (Stage 2)**: A Diffusion Transformer generates these latents from noise, properly conditioned on physical parameters (Reynolds number, etc.) via text prompts.

## Project Structure

```bash
├── data/                   # Dataset files (.h5)
├── src/                    # Source code
│   ├── data/               # Dataset loaders and processing
│   ├── models/             # GINO-VAE, DiT, and FNO models
├── scripts/                # Training and generation scripts
│   ├── train_ae.py         # Stage 1: Train GINO-VAE
│   ├── train_diffusion.py  # Stage 2: Train Latent Diffusion
│   ├── generate_diffusion.py # Generate samples
│   └── visualize_ae.py     # Verify reconstruction
├── results/                # Output images and plots
└── README.md
```

## Setup

1.  **Environment**: Ensure you have Python 3.8+ and PyTorch installed.
    ```bash
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    pip install numpy scipy matplotlib h5py transformers
    ```
2.  **Data**: Place `train_downsampled_labeled.h5` in the root directory (or specify path).

## Usage

### 1. Train GINO-VAE (Stage 1)
Compresses the physics data.
```bash
# Fast mode (debugging on 1000 frames)
python scripts/train_ae.py --fast --epochs 5

# Full training
python scripts/train_ae.py --epochs 50 --batch_size 32
```
*   **Output**: Saves `mesh_ae_final.pth`.

### 2. specific: Visualize Reconstruction
Verify that the VAE can reconstruct the flow fields accurately.
```bash
python scripts/visualize_ae.py
```
*   **Output**: Check `results/ae_reconstruction.png`.

### 3. Train Latent Diffusion (Stage 2)
Trains the DiT to generate flow latents. This requires a trained `mesh_ae_final.pth`.
```bash
python scripts/train_diffusion.py --epochs 100
```
*   **Output**: Saves `dit_final.pth`.

### 4. Generate Simulations
Generate new flow fields from text prompts.
```bash
python scripts/generate_diffusion.py
```
*   **Output**: Check `results/dit_generation.png`.

## Model Architecture details
*   **GINO-VAE**: Maps `(x,y)` mesh points to a `64x64` Grid using `KernelAggregator`, encodes to `16x16x16` latents via CNN, applies KL regularization, and decodes back to mesh.
*   **DiT**: A Transformer backbone operating on flattened latent patches, conditioned on `RoBERTa` text embeddings.
