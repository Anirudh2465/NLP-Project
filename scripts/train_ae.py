import sys
import os

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.data.dataset import MeshDataset
import torch.nn.functional as F
from src.data.dataset import MeshDataset
import torch.nn.functional as F
from src.models.autoencoder import MeshAutoencoder
import argparse
from torch.nn.utils.rnn import pad_sequence

def pad_collate(batch):
    # batch: list of (pos, features, prompt) tuples
    pos_list = [item[0] for item in batch]
    pos_list = [item[0] for item in batch]
    feat_list = [item[1] for item in batch]
    
    # Debug types
    if len(pos_list) > 0:
         if not isinstance(pos_list[0], torch.Tensor):
             print(f"DEBUG: pos_list[0] is {type(pos_list[0])}: {pos_list[0]}")
         if not isinstance(feat_list[0], torch.Tensor):
             print(f"DEBUG: feat_list[0] is {type(feat_list[0])}: {feat_list[0]}")
    # item[2] is prompt, ignored here
    
    pos_padded = pad_sequence(pos_list, batch_first=True, padding_value=0.0)
    feat_padded = pad_sequence(feat_list, batch_first=True, padding_value=0.0)
    
    lengths = torch.tensor([len(p) for p in pos_list])
    max_len = pos_padded.size(1)
    mask = torch.arange(max_len).expand(len(lengths), max_len) < lengths.unsqueeze(1)
    
    return pos_padded, feat_padded, mask

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    dataset = MeshDataset(args.data_path)
    if len(dataset) == 0:
        print("Dataset empty.")
        return

    if args.fast:
        print("Running in FAST mode (Subset 1000 frames).")
        from torch.utils.data import Subset
        if len(dataset) > 1000:
             dataset = Subset(dataset, range(1000))
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=pad_collate)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=pad_collate)
    
    model = MeshAutoencoder().to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    print(f"Starting AE training for {args.epochs} epochs...")
    
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        
        for pos, x, mask in train_loader:
            pos, x, mask = pos.to(device), x.to(device), mask.to(device)
            
            optimizer.zero_grad()
            rec, posterior = model(pos, x, mask)
            
            # Masked MSE Loss
            mask_expanded = mask.unsqueeze(-1).expand_as(rec)
            rec_valid = rec[mask_expanded]
            x_valid = x[mask_expanded]
            
            recon_loss = F.mse_loss(rec_valid, x_valid)
            
            # KL Loss
            mean = posterior['mean']
            logvar = posterior['logvar']
            
            # KL = -0.5 * sum(1 + logvar - mean^2 - exp(logvar))
            kl_loss = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp())
            kl_loss = kl_loss / pos.size(0) # Mean over batch
            
            kl_weight = 1e-6 
            loss = recon_loss + kl_weight * kl_loss
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for pos, x, mask in val_loader:
                 pos, x, mask = pos.to(device), x.to(device), mask.to(device)
                 rec, posterior = model(pos, x, mask)
                 
                 mask_expanded = mask.unsqueeze(-1).expand_as(rec)
                 rec_valid = rec[mask_expanded]
                 x_valid = x[mask_expanded]
                 
                 val_loss += F.mse_loss(rec_valid, x_valid).item()
                 
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        print(f"Epoch {epoch+1}/{args.epochs} - Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}")
        
    torch.save(model.state_dict(), "mesh_ae_final.pth")
    print("Training complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="train_downsampled_labeled.h5")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--fast", action="store_true", help="Run on a small subset for quick debugging")
    
    args = parser.parse_args()
    train(args)
