import torch
import torch.nn as nn
import torch.nn.functional as F

class KernelAggregator(nn.Module):
    """
    Maps unstructured points to a regular grid using a learnable RBF kernel.
    """
    def __init__(self, grid_size=64, in_features=3, hidden_dim=32):
        super(KernelAggregator, self).__init__()
        self.grid_size = grid_size
        self.sigma = nn.Parameter(torch.tensor(0.1)) # Learnable bandwidth
        
        # Grid anchors: (1, grid_size*grid_size, 2)
        grid_x, grid_y = torch.meshgrid(torch.linspace(0, 1.6, grid_size), torch.linspace(0, 0.41, grid_size), indexing='ij')
        self.register_buffer('grid_pos', torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1).unsqueeze(0))
        
        self.feature_mlp = nn.Linear(in_features, hidden_dim)

    def forward(self, pos, features, mask=None):
        # pos: (B, N, 2)
        # features: (B, N, C)
        # mask: (B, N) or (B, N, 1) - True for valid, False for padded
        
        B, N, _ = pos.shape
        
        # Compute distances between mesh points and grid anchors
        # grid: (1, G*G, 2), pos: (B, N, 2)
        # dist: (B, G*G, N)
        dist = torch.cdist(self.grid_pos, pos) # (B, G*G, N)
        
        # RBF Weighting: w = exp(-dist^2 / 2*sigma^2)
        weights = torch.exp(-dist**2 / (2 * self.sigma**2))
        
        if mask is not None:
            # mask: (B, N) -> (B, 1, N)
            if mask.ndim == 2:
                mask = mask.unsqueeze(1)
            weights = weights * mask
        
        # Aggregation: (B, G*G, N) @ (B, N, C) -> (B, G*G, C)
        grid_features = torch.bmm(weights, features)
        
        # Transform features
        grid_features = self.feature_mlp(grid_features) # (B, G*G, H)
        
        # Reshape to image: (B, H, G, G)
        return grid_features.permute(0, 2, 1).reshape(B, -1, self.grid_size, self.grid_size)

class MeshDecoder(nn.Module):
    """
    Decodes from grid back to mesh points.
    """
    def __init__(self, grid_size=64, out_features=3, hidden_dim=32):
        super(MeshDecoder, self).__init__()
        self.grid_size = grid_size
        self.feature_mlp = nn.Linear(hidden_dim, out_features)

    def forward(self, grid_features, query_pos):
        # grid_features: (B, H, G, G)
        # query_pos: (B, N, 2)
        
        # Normalize query_pos to [-1, 1] for grid_sample
        # Domain: x in [0, 1.6], y in [0, 0.41]
        grid_sample_pos = query_pos.clone()
        grid_sample_pos[:, :, 0] = (grid_sample_pos[:, :, 0] / 1.6) * 2 - 1
        grid_sample_pos[:, :, 1] = (grid_sample_pos[:, :, 1] / 0.41) * 2 - 1
        
        # grid_sample expects (B, N, 1, 2) for 4D input
        grid_sample_pos = grid_sample_pos.unsqueeze(2) 
        
        # Sample: (B, H, N, 1)
        sampled = F.grid_sample(grid_features, grid_sample_pos, align_corners=True)
        
        # Reshape: (B, H, N) -> (B, N, H)
        sampled = sampled.squeeze(3).permute(0, 2, 1)
        
        # Project to output
        out = self.feature_mlp(sampled)
        return out

class MeshAutoencoder(nn.Module):
    def __init__(self, in_features=3, latent_dim=16):
        super(MeshAutoencoder, self).__init__()
        
        self.aggregator = KernelAggregator(grid_size=64, in_features=in_features, hidden_dim=32)
        
        # VAE Encoder
        # Input: 32 channels (from aggregator)
        # Output: 2 * latent_dim channels (Mean + LogVar)
        self.encoder = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # (64, 32, 32)
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # (128, 16, 16)
            nn.ReLU(),
            nn.Conv2d(128, 2 * latent_dim, kernel_size=3, stride=1, padding=1), # (32, 16, 16)
        )
        
        self.decoder_cnn = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), # (64, 32, 32)
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), # (32, 64, 64)
            nn.ReLU()
        )
        
        self.mesh_decoder = MeshDecoder(grid_size=64, out_features=in_features, hidden_dim=32)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, pos, features, mask=None):
        # Encode
        grid = self.aggregator(pos, features, mask) # (B, 32, 64, 64)
        
        # VAE Encoder output (B, 2*C, H, W)
        h = self.encoder(grid)
        mean, logvar = torch.chunk(h, 2, dim=1) # Each (B, 16, 16, 16)
        
        z = self.reparameterize(mean, logvar) # (B, 16, 16, 16)
        
        # Decode
        rec_grid = self.decoder_cnn(z) # (B, 32, 64, 64)
        out = self.mesh_decoder(rec_grid, pos)
        
        return out, {'mean': mean, 'logvar': logvar, 'sample': z}
