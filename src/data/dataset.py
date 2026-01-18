import torch
from torch.utils.data import Dataset
import h5py
import numpy as np
import os

class FlowDataset(Dataset):
    def __init__(self, h5_file, grid_size=(128, 32)):
        self.h5_file = h5_file
        self.grid_size = grid_size
        
        self.keys = []
        try:
            with h5py.File(h5_file, 'r') as f:
                self.keys = list(f.keys())
            print(f"[FlowDataset] Loaded {len(self.keys)} samples from {h5_file}")
        except IOError:
            print(f"[FlowDataset] File {h5_file} not found.")

    def __len__(self):
        return len(self.keys)
    
    def __getitem__(self, idx):
        key = self.keys[idx]
        with h5py.File(self.h5_file, 'r') as f:
            group = f[key]
            
            # Load preprocessed fields: (100, 128, 32, 3)
            grid_fields = group['fields'][:]
            
            # Load metadata
            re = 0.0
            radius = 0.0
            pos = [0.0, 0.0]
            
            if 'metadata' in group:
                 meta = group['metadata']
                 # Retrieve metadata values safely
                 if 'reynolds_number' in meta:
                     val = meta['reynolds_number']
                     re = val[()] if val.ndim == 0 else val[0]
                 if 'radius' in meta:
                     val = meta['radius']
                     radius = val[()] if val.ndim == 0 else val[0]
                 if 'center' in meta:
                     pos = meta['center'][:]

        # Normalize Parameters (Approximate ranges)
        re_norm = (re - 100) / 4000.0
        
        # Construct Parameter Map
        nx, ny = self.grid_size
        param_map = np.zeros((4, nx, ny), dtype=np.float32)
        param_map[0, :, :] = re_norm
        param_map[1, :, :] = radius
        param_map[2, :, :] = pos[0]
        param_map[3, :, :] = pos[1]
        
        # Prepare Tensors
        # Input: Parameters (4 channels)
        input_tensor = torch.tensor(param_map, dtype=torch.float).permute(1, 2, 0) # (128, 32, 4)
        
        # Target: All timesteps (25 steps targeted for prediction)
        # Note: Original is (100, 128, 32, 3).
        # We take first 25 for training target.
        # Permute to (Channels, Width, Height) -> FNO output flattened channels
        target_slice = grid_fields[:25] # (25, 128, 32, 3)
        target_tensor = torch.tensor(target_slice, dtype=torch.float)
        
        # Flatten time and channels: (25, 3) -> 75 channels
        # Target shape for FNO: (128, 32, 75)
        # grid_fields shape (T, X, Y, C)
        # target_tensor: (25, 128, 32, 3)
        target_flat = target_tensor.permute(1, 2, 0, 3).reshape(nx, ny, -1) # (128, 32, 75)
        
        return input_tensor, target_flat

class MeshDataset(Dataset):
    "Dataset for unstructured mesh autoencoder training"
    def __init__(self, h5_file):
        self.h5_file = h5_file
        self.keys = []
        try:
            with h5py.File(h5_file, 'r') as f:
                self.keys = list(f.keys())
            print(f"[MeshDataset] Loaded {len(self.keys)} samples from {h5_file}")
        except IOError:
            print(f"[MeshDataset] File {h5_file} not found.")

    def __len__(self):
        return len(self.keys) * 100 # Total frames = samples * timesteps

    def __getitem__(self, idx):
        # idx maps to (sample_idx, time_idx)
        sample_idx = idx // 100
        time_idx = idx % 100
        
        key = self.keys[sample_idx]
        
        with h5py.File(self.h5_file, 'r') as f:
            group = f[key]
            
            # Load mesh (constant per sample usually, but we load it)
            mesh_pos = group['mesh_pos'][:] # (N_points, 2)
            
            # Load fields at specific timestep
            u = group['u'][time_idx] # (N_points,)
            v = group['v'][time_idx] # (N_points,)
            p = group['pressure'][time_idx] # (N_points, 1) or (N_points,)
            if p.ndim == 2: p = p.squeeze(-1)
            
            # Stack features: (N_points, 3) -> (u, v, p)
            features = np.stack([u, v, p], axis=1)
            
            # Normalize? (Simple min-max or standardization)
            # For now, return raw. Normalization should be handled carefully.
            
            # Generate Text Prompt
            # Need to retrieve metadata for this sample (idx // 100)
            # We already have sample_idx.
            # Metadata might need to be loaded from group.
            re, radius, pos_center = 0.0, 0.0, [0.0, 0.0]
            if 'metadata' in group:
                 meta = group['metadata']
                 if 'reynolds_number' in meta:
                     val = meta['reynolds_number']
                     re = val[()] if val.ndim == 0 else val[0]
                 if 'radius' in meta:
                     val = meta['radius']
                     radius = val[()] if val.ndim == 0 else val[0]
                 if 'center' in meta:
                     pos_center = meta['center'][:]
            
            prompt = f"Fluid flow with Reynolds number {re:.1f}, cylinder radius {radius:.2f} at position ({pos_center[0]:.2f}, {pos_center[1]:.2f})"
            
            return torch.tensor(mesh_pos, dtype=torch.float), torch.tensor(features, dtype=torch.float), prompt
