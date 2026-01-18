import sys
import os

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from src.data.dataset import MeshDataset
from src.models.autoencoder import MeshAutoencoder
from src.models.diffusion import DiT2D, TextEncoder
import argparse
from torch.nn.utils.rnn import pad_sequence

def pad_collate(batch):
    # batch: list of (pos, features, prompt)
    pos_list = [item[0] for item in batch]
    feat_list = [item[1] for item in batch]
    prompt_list = [item[2] for item in batch]
    
    pos_padded = pad_sequence(pos_list, batch_first=True, padding_value=0.0)
    feat_padded = pad_sequence(feat_list, batch_first=True, padding_value=0.0)
    
    lengths = torch.tensor([len(p) for p in pos_list])
    max_len = pos_padded.size(1)
    mask = torch.arange(max_len).expand(len(lengths), max_len) < lengths.unsqueeze(1)
    
    return pos_padded, feat_padded, mask, prompt_list

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Load Data
    dataset = MeshDataset(args.data_path)
    if len(dataset) > args.max_frames:
        dataset = Subset(dataset, range(args.max_frames))
        print(f"Subsetting to first {args.max_frames} frames.")
    
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=pad_collate)
    
    # 2. Load Frozen AE
    ae = MeshAutoencoder().to(device)
    try:
        ae.load_state_dict(torch.load(args.ae_path, map_location=device, weights_only=False))
    except:
         ae.load_state_dict(torch.load(args.ae_path, map_location=device))
    ae.eval()
    for p in ae.parameters():
        p.requires_grad = False
        
    # 3. Init Models
    text_encoder = TextEncoder().to(device)
    model = DiT2D(input_size=16, in_channels=16, hidden_size=args.hidden_size, depth=args.depth).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    mse = nn.MSELoss()
    
    print(f"Starting DiT training for {args.epochs} epochs...")
    
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        
        for pos, x, mask, prompts in loader:
            pos, x, mask = pos.to(device), x.to(device), mask.to(device)
            
            # Encode Latents
            with torch.no_grad():
                # We need features and mask. 
                # AE forward returns (rec, posterior). posterior is dict.
                _, posterior = ae(pos, x, mask) 
                latents = posterior['sample'] # (B, 16, 16, 16)
                
                # Scale latents? Standard diffusion practice is to keep them unit variance.
                # For now assume AE output is reasonable.
                # latents: (B, 16, 16, 16).
            
            # Encode Text
            # prompts is list of strings
            text_emb = text_encoder(prompts, device) # (B, 768)
            
            # Diffusion Forward
            t = torch.randint(0, 1000, (latents.shape[0],), device=device).long()
            
            # Noise Schedule (Linear)
            beta_start, beta_end = 1e-4, 0.02
            betas = torch.linspace(beta_start, beta_end, 1000, device=device)
            alphas = 1. - betas
            alphas_cumprod = torch.cumprod(alphas, dim=0)
            
            alpha_t = alphas_cumprod[t][:, None, None, None]
            sqrt_alpha_t = torch.sqrt(alpha_t)
            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)
            
            noise = torch.randn_like(latents)
            x_t = sqrt_alpha_t * latents + sqrt_one_minus_alpha_t * noise
            
            # Predict Noise
            pred_noise = model(x_t, t, text_emb)
            
            loss = mse(pred_noise, noise)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{args.epochs} - Loss: {train_loss/len(loader):.6f}")
        
    torch.save(model.state_dict(), "dit_final.pth")
    print("Training complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="train_downsampled_labeled.h5")
    parser.add_argument("--ae_path", type=str, default="mesh_ae_final.pth")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100) # DiT needs more epochs
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_frames", type=int, default=1000)
    parser.add_argument("--hidden_size", type=int, default=128) # Smaller for quick training
    parser.add_argument("--depth", type=int, default=4)
    
    args = parser.parse_args()
    train(args)
