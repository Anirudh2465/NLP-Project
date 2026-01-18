import torch
import torch.nn as nn
import math
from transformers import AutoModel, AutoTokenizer

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Linear(hidden_size * 4, hidden_size)
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        # x: (B, L, D)
        # c: (B, D) - conditioning from timestep + text
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        
        # Self-Attention
        x_norm = self.norm1(x)
        x_norm = x_norm * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        x = x + gate_msa.unsqueeze(1) * self.attn(x_norm, x_norm, x_norm)[0]
        
        # MLP
        x_norm = self.norm2(x)
        x_norm = x_norm * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(x_norm)
        
        return x

class TextEncoder(nn.Module):
    def __init__(self, model_name="roberta-base", freeze=True):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
                
    def forward(self, prompts, device):
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        # Use CLS token or average pooling? CLS for sentence level.
        return outputs.last_hidden_state[:, 0, :] # (B, 768)

class DiffusionTransformer(nn.Module):
    def __init__(self, input_size=16, in_channels=16, hidden_size=384, depth=4, num_heads=8):
        super().__init__()
        self.in_channels = in_channels
        self.input_size = input_size
        
        # Patchify? Or just flatten channels?
        # Latents are (B, 16, 16, 16). 
        # Treat as sequence length 16*16*16 = 4096? Too long for standard attn?
        # Maybe 3D patchify. 2x2x2 patches -> 8x8x8 = 512 tokens.
        self.patch_size = 2
        self.num_patches = (input_size // self.patch_size) ** 3
        self.patch_dim = in_channels * self.patch_size**3
        
        self.x_embed = nn.Linear(self.patch_dim, hidden_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, hidden_size))
        
        self.t_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        
        # Text embedding projection
        self.text_proj = nn.Linear(768, hidden_size) # RoBERTa dim -> hidden
        
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads) for _ in range(depth)
        ])
        
        self.final_layer = nn.Sequential(
            nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6),
            nn.Linear(hidden_size, self.patch_dim, bias=True)
        )
        
    def unpatchify(self, x):
        # x: (B, N, patch_dim) -> (B, C, H, W, D)
        # N = 512, patch_dim = C * 8
        p = self.patch_size
        c = self.in_channels
        h = w = d = self.input_size // p
        
        x = x.reshape(x.shape[0], h, w, d, p, p, p, c)
        x = torch.einsum('nhwdpqr c->nc hp wq dr', x)
        return x

    def patchify(self, x):
        # x: (B, C, H, W, D) -> (B, N, patch_dim)
        B, C, H, W, D = x.shape
        p = self.patch_size
        h = H // p
        w = W // p
        d = D // p
        
        x = x.reshape(B, C, h, p, w, p, d, p)
        x = torch.einsum('nchpwqdr->nhwd pqr c', x)
        x = x.reshape(B, h*w*d, C*p*p*p)
        return x

    def forward(self, x, t, text_emb):
        # x: (B, 16, 16, 16) - Latent (implicit C=16?) 
        # Wait, AE output z is (B, 16, 16, 16). Is 16 channels? 
        # In AE: nn.Conv2d(128, latent_dim, 3, 1, 1). 
        # Wait, AE used Conv2d. So AE z is (B, C, H, W).
        # My plan said "uniform latent grid 16x16x16".
        # AE code: `z = self.encoder(grid)` where grid is (B, 32, 64, 64).
        # Encoder: 32->64(32x32)->128(16x16)->latent_dim(16x16).
        # So z is (B, 16, 16, 16). 16 Channels, 16x16 spatial.
        # It's a 2D grid of 16x16 with 16 channels.
        # Effectively 16x16x16 volume if we interpret channels as depth.
        # So shape is (B, 16, 16, 16).
        
        x = self.patchify(x.unsqueeze(-1)) if x.ndim==4 else self.patchify(x) 
        # Oops, if x is (B, 16, 16, 16) (C, H, W).
        # We can just treat it as (B, C, H, W). 
        # Patchify logic above assumes 3D volume (C, H, W, D).
        # Let's adjust for 2D Grid (C, H, W).
        # C=16, H=16, W=16. 
        # Patch 2x2. -> 8x8 patches = 64 tokens.
        # Patch dim = 16 * 2*2 = 64.
        pass
        
class DiT2D(nn.Module):
    """
    DiT for (B, C, H, W) latents.
    """
    def __init__(self, input_size=16, in_channels=16, hidden_size=384, depth=4, num_heads=8, patch_size=2):
        super().__init__()
        self.in_channels = in_channels
        self.input_size = input_size
        self.patch_size = patch_size
        
        self.num_patches = (input_size // patch_size) ** 2
        self.patch_dim = in_channels * patch_size ** 2
        
        self.x_embed = nn.Linear(self.patch_dim, hidden_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, hidden_size))
        
        self.t_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        
        self.text_proj = nn.Linear(768, hidden_size)
        
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads) for _ in range(depth)
        ])
        
        self.final_layer = nn.Sequential(
            nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6),
            nn.Linear(hidden_size, self.patch_dim, bias=True)
        )

    def patchify(self, x):
        # x: (B, C, H, W)
        p = self.patch_size
        B, C, H, W = x.shape
        x = x.reshape(B, C, H//p, p, W//p, p)
        x = torch.einsum('nchpwq->nhw pqc', x)
        x = x.reshape(B, (H//p)*(W//p), C*p*p)
        return x

    def unpatchify(self, x):
        # x: (B, N, patch_dim)
        p = self.patch_size
        h = w = int(x.shape[1]**.5)
        B = x.shape[0]
        C = self.in_channels
        
        x = x.reshape(B, h, w, p, p, C)
        x = torch.einsum('nhwpqc->nchpwq', x)
        x = x.reshape(B, C, h*p, w*p)
        return x

    def forward(self, x, t, text_emb):
        # x: (B, C, H, W)
        x = self.patchify(x) # (B, N, D_p)
        x = self.x_embed(x) + self.pos_embed # (B, N, D)
        
        t_emb = self.t_embed(t) # (B, D)
        text_cond = self.text_proj(text_emb) # (B, D)
        cond = t_emb + text_cond # Combine conditions
        
        for block in self.blocks:
            x = block(x, cond)
            
        x = self.final_layer(x)
        x = self.unpatchify(x)
        return x
