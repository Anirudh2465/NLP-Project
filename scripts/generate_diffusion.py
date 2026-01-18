import sys
import os
import torch
import matplotlib.pyplot as plt
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from src.models.diffusion import DiT2D, TextEncoder
from src.models.autoencoder import MeshAutoencoder

def generate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load Models
    ae = MeshAutoencoder().to(device)
    try:
        ae.load_state_dict(torch.load("mesh_ae_final.pth", map_location=device, weights_only=False))
    except:
        ae.load_state_dict(torch.load("mesh_ae_final.pth", map_location=device))
    ae.eval()
    
    text_encoder = TextEncoder().to(device)
    
    dit = DiT2D(input_size=16, in_channels=16, hidden_size=128, depth=4).to(device)
    try:
        dit.load_state_dict(torch.load("dit_final.pth", map_location=device, weights_only=False))
    except:
        dit.load_state_dict(torch.load("dit_final.pth", map_location=device))
    dit.eval()
    
    # Prompt
    prompt = "Fluid flow with Reynolds number 200.0, cylinder radius 0.05 at position (0.50, 0.20)"
    print(f"Generating for prompt: {prompt}")
    
    with torch.no_grad():
        text_emb = text_encoder([prompt], device)
        
        # Start from Noise
        # Latent shape: (1, 16, 16, 16)
        # Treated as (1, 16, 16, 16) tensor in DiT (channels=16).
        latents = torch.randn(1, 16, 16, 16, device=device)
        
        # Denoise Loop (DDPM - inefficient but standard)
        num_steps = 1000
        
        beta_start, beta_end = 1e-4, 0.02
        betas = torch.linspace(beta_start, beta_end, num_steps, device=device)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.tensor([1.], device=device), alphas_cumprod[:-1]])
        
        for t in reversed(range(num_steps)):
            t_batch = torch.full((1,), t, device=device, dtype=torch.long)
            
            # Predict noise
            pred_noise = dit(latents, t_batch, text_emb)
            
            # Update latent
            alpha_t = alphas[t]
            alpha_bar_t = alphas_cumprod[t]
            
            # mean = 1/sqrt(alpha) * (x_t - (1-alpha)/sqrt(1-alpha_bar) * noise)
            mean = (1 / torch.sqrt(alpha_t)) * (latents - ((1 - alpha_t) / torch.sqrt(1 - alpha_bar_t)) * pred_noise)
            
            if t > 0:
                # variance = beta * (1-alpha_bar_prev) / (1-alpha_bar)
                # simplied to beta for large T
                sigma = torch.sqrt(betas[t])
                noise = torch.randn_like(latents)
                latents = mean + sigma * noise
            else:
                latents = mean
                
        # Decode
        # Need grid positions to decode TO. 
        # We don't have mesh positions since we are generating from scratch.
        # We can decode to a regular grid or just reuse some mesh points from dataset.
        # Let's decode to a regular grid for visualization.
        
        # Create a regular grid of query points
        nx, ny = 100, 50
        x = torch.linspace(0, 1.6, nx)
        y = torch.linspace(0, 0.41, ny)
        grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')
        query_pos = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1).unsqueeze(0).to(device) # (1, N, 2)
        
        # MeshDecoder forward(grid_features, query_pos)
        # grid_features expects (B, 32, 64, 64).
        # Our latents are z (1, 16, 16, 16).
        # We need to run decoder_cnn part of AE first.
        
        rec_grid = ae.decoder_cnn(latents) # (1, 32, 64, 64)
        out = ae.mesh_decoder(rec_grid, query_pos) # (1, N, 3)
        
        out = out.squeeze(0).cpu().numpy()
        
        u = out[:, 0].reshape(nx, ny)
        
        plt.figure(figsize=(10, 4))
        plt.imshow(u.T, origin='lower', extent=[0, 1.6, 0, 0.41], cmap='viridis')
        plt.title(f"Generated Flow: {prompt}")
        plt.colorbar()
        plt.savefig("dit_generation.png")
        print("Saved dit_generation.png")

if __name__ == "__main__":
    generate()
