import torch
import sys
import os
import matplotlib.pyplot as plt
import numpy as np

# Add src to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(current_dir))

from src.data.dataset import FlowDataset
from src.models.fno import FNO2d

GRID_PATH = "train_grid_128x32.h5"
MODEL_PATH = "fno_final.pth"

def verify():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load Model
    # Must match training config: 12 modes, 32 width, 4 in, 75 out.
    model = FNO2d(modes1=12, modes2=12, width=32, in_channels=4, out_channels=75).to(device)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False), strict=False)
    except TypeError:
         # Fallback for older pytorch
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device), strict=False)
    model.eval()
    
    dataset = FlowDataset(GRID_PATH)
    if len(dataset) == 0:
        print("No data.")
        return

    x, y_true = dataset[0] 
    
    input_tensor = x.unsqueeze(0).to(device) # (1, 128, 32, 4)
    with torch.no_grad():
        out = model(input_tensor) # (1, 128, 32, 75)
        
    out = out.squeeze(0).cpu().numpy()
    y_true = y_true.numpy()
    
    # Check ranges
    print(f"True range: {y_true.min()} to {y_true.max()}")
    print(f"Pred range: {out.min()} to {out.max()}")
    
    timesteps = [0, 10, 24]
    fig, axes = plt.subplots(3, 2, figsize=(12, 8))
    
    for i, t in enumerate(timesteps):
        u_idx = t * 3
        u_pred = out[:, :, u_idx]
        u_true = y_true[:, :, u_idx]
        
        ax1 = axes[i, 0]
        im1 = ax1.imshow(u_true.T, origin='lower', cmap='viridis')
        ax1.set_title(f'True u (t={t})')
        plt.colorbar(im1, ax=ax1)
        
        ax2 = axes[i, 1]
        im2 = ax2.imshow(u_pred.T, origin='lower', cmap='viridis')
        ax2.set_title(f'Pred u (t={t})')
        plt.colorbar(im2, ax=ax2)
        
    plt.tight_layout()
    plt.savefig("fno_neuralop_verification.png")
    print("Saved fno_neuralop_verification.png")

if __name__ == "__main__":
    verify()
