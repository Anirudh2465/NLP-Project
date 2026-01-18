import torch
import sys
import os
import matplotlib.pyplot as plt
import numpy as np
import scipy.interpolate

# Add project root path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from src.data.dataset import MeshDataset
from src.models.autoencoder import MeshAutoencoder

DATA_PATH = "train_downsampled_labeled.h5"
MODEL_PATH = "mesh_ae_final.pth" # Or checkpoint

def visualize():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load Dataset (First 100 frames = 1 sample)
    dataset = MeshDataset(DATA_PATH)
    if len(dataset) == 0:
        return
        
    # Get frame 0 and frame 50 of first sample
    # idx 0 -> sample 0, time 0
    # idx 50 -> sample 0, time 50
    indices = [0, 50]
    
    model = MeshAutoencoder().to(device)
    if os.path.exists(MODEL_PATH):
        try:
             model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False))
        except:
             model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    else:
        print(f"Model {MODEL_PATH} not found. Using random weights.")
        
    model.eval()
    
    fig, axes = plt.subplots(len(indices), 3, figsize=(15, 5 * len(indices)))
    
    for i, idx in enumerate(indices):
        pos, x = dataset[idx]
        # pos: (N, 2), x: (N, 3)
        
        pos = pos.unsqueeze(0).to(device)
        x = x.unsqueeze(0).to(device)
        
        with torch.no_grad():
            rec, z = model(pos, x)
            # rec: (1, N, 3)
            
        pos_np = pos.squeeze(0).cpu().numpy()
        u_true = x.squeeze(0).cpu().numpy()[:, 0]
        u_rec = rec.squeeze(0).cpu().numpy()[:, 0]
        
        # Plot unstructured data using tricontourf
        ax_true = axes[0] if len(indices)==1 else axes[i, 0]
        ax_rec = axes[1] if len(indices)==1 else axes[i, 1]
        ax_err = axes[2] if len(indices)==1 else axes[i, 2]
        
        # True
        tc = ax_true.tricontourf(pos_np[:,0], pos_np[:,1], u_true, levels=128, cmap='viridis')
        ax_true.set_title(f"True U (idx={idx})")
        plt.colorbar(tc, ax=ax_true)
        
        # Rec
        tc2 = ax_rec.tricontourf(pos_np[:,0], pos_np[:,1], u_rec, levels=128, cmap='viridis')
        ax_rec.set_title(f"Rec U (idx={idx})")
        plt.colorbar(tc2, ax=ax_rec)
        
        # Error
        err = np.abs(u_true - u_rec)
        tc3 = ax_err.tricontourf(pos_np[:,0], pos_np[:,1], err, levels=128, cmap='inferno')
        ax_err.set_title(f"Abs Error (Mean={err.mean():.4f})")
        plt.colorbar(tc3, ax=ax_err)
        
    plt.tight_layout()
    plt.savefig("ae_reconstruction.png")
    print("Saved ae_reconstruction.png")

if __name__ == "__main__":
    visualize()
