import sys
import os

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

# Redirect output for logging
# sys.stdout = open("train_log_neuralop.txt", "w", encoding="utf-8")
# sys.stderr = sys.stdout

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.data.dataset import FlowDataset
from src.models.fno import FNO2d
import argparse
from neuralop.losses import LpLoss

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if not os.path.exists(args.data_path):
        print(f"Data file {args.data_path} not found.")
        return

    dataset = FlowDataset(args.data_path)
    if len(dataset) == 0:
        print("Dataset empty.")
        return

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Model config for 25-frame rollout
    # Input: 4 param channels. 
    # Output: 75 channels (3 fields * 25 steps).
    model = FNO2d(modes1=args.modes, modes2=args.modes, width=args.width, in_channels=4, out_channels=75).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # LpLoss (Relative L2 Error)
    # d=2 for 2D field, but output is flattened channels (X, Y, C).
    # LpLoss expects [batch, ...] and reduction handles batch.
    # We should reshape to [batch, x, y, channels] or similar.
    # LpLoss: ||x - y|| / ||y||
    criterion = LpLoss(d=2, p=2, reduction='mean') 
    
    print(f"Starting training for {args.epochs} epochs with neuraloperator...")
    
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            # x: [B, X, Y, 4]
            # y: [B, X, Y, 75]
            
            optimizer.zero_grad()
            out = model(x) # [B, X, Y, 75]
            
            # LpLoss expects [B, C, X, Y] usually for d=2 (channels, x, y) or [B, X, Y] for d=2?
            # Standard LpLoss in neuralop checks dimensions. 
            # If we want to compute relative error over (X, Y) for each channel and batch? 
            # Or sum over channels?
            # Let's try permuting to [B, C, X, Y]
            out_p = out.permute(0, 3, 1, 2)
            y_p = y.permute(0, 3, 1, 2)
            
            loss = criterion(out_p, y_p)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        scheduler.step()
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                out_p = out.permute(0, 3, 1, 2)
                y_p = y.permute(0, 3, 1, 2)
                val_loss += criterion(out_p, y_p).item()
                
        train_loss /= len(train_loader) if len(train_loader) > 0 else 1
        val_loss /= len(val_loader) if len(val_loader) > 0 else 1
        
        print(f"Epoch {epoch+1}/{args.epochs} - Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}")
        
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f"checkpoint_{epoch+1}.pth")
            
    torch.save(model.state_dict(), "fno_final.pth")
    print("Training complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="train_grid_128x32.h5")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--modes", type=int, default=12)
    parser.add_argument("--width", type=int, default=32)
    
    args = parser.parse_args()
    train(args)
