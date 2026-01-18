import h5py
import numpy as np
import os
from tqdm import tqdm
from scipy.spatial import Delaunay

def preprocess_to_grid(h5_path, output_path, grid_size=(128, 32)):
    """
    Interpolates unstructured HDF5 data to a regular grid using Delaunay Triangulation.
    """
    domain_x = (0, 1.6)
    domain_y = (0, 0.41)
    
    print(f"Preprocessing {h5_path} -> {output_path}")
    
    # 1. Create Grid
    grid_x, grid_y = np.mgrid[domain_x[0]:domain_x[1]:complex(0, grid_size[0]), 
                              domain_y[0]:domain_y[1]:complex(0, grid_size[1])]
    grid_points = np.stack([grid_x.flatten(), grid_y.flatten()], axis=1)
    
    # 2. Build Triangulation (from first sample)
    with h5py.File(h5_path, 'r') as src:
        first_key = list(src.keys())[0]
        mesh_pos = src[first_key]['mesh_pos'][:]
        
    tri = Delaunay(mesh_pos)
    print("Delaunay triangulation computed.")
    
    # 3. Pre-compute Barycentric Coordinates
    simplex = tri.find_simplex(grid_points)
    valid = simplex != -1
    simplex = simplex[valid]
    grid_points_valid = grid_points[valid]
    
    X = tri.transform[simplex, :2]
    Y = grid_points_valid - tri.transform[simplex, 2]
    b = np.einsum('ijk,ik->ij', X, Y)
    bary = np.c_[b, 1 - b.sum(axis=1)]
    vertices = tri.simplices[simplex]
    
    def fast_interp(values):
        # values: (N_mesh_points, C) -> output: (N_grid_flat, C)
        v_vals = values[vertices] # (N_valid, 3, C)
        interp_vals = np.einsum('ij,ijk->ik', bary, v_vals)
        result = np.zeros((grid_points.shape[0], values.shape[1]), dtype=values.dtype)
        result[valid] = interp_vals
        return result.reshape(grid_size[0], grid_size[1], -1)

    # 4. Process all samples
    if os.path.exists(output_path):
        mode = 'r+' 
    else:
        mode = 'w'

    with h5py.File(h5_path, 'r') as src, h5py.File(output_path, mode) as dst:
        keys = list(src.keys())
        for key in tqdm(keys, desc="Processing samples"):
            if key in dst:
                continue
            
            g = src[key]
            try:
                u = g['u'][:]
                v = g['v'][:]
                p = g['pressure'][:]
                if p.ndim == 3: p = p.squeeze(-1)
                
                # Validation
                if u.shape[1] != mesh_pos.shape[0]:
                    print(f"Skipping {key}: shape mismatch")
                    continue
                    
                combined = np.stack([u, v, p], axis=2) # (T, N, 3)
                
                # Reshape for interpolation: (N, T*3)
                vals_for_interp = combined.transpose(1, 0, 2).reshape(u.shape[1], -1)
                
                # Interpolate
                grid_flat = fast_interp(vals_for_interp) # (128, 32, T*3)
                
                # Reshape back: (128, 32, T, 3) -> (T, 128, 32, 3)
                T = u.shape[0]
                grid_final = grid_flat.reshape(grid_size[0], grid_size[1], T, 3).transpose(2, 0, 1, 3)
                
                grp = dst.create_group(key)
                grp.create_dataset('fields', data=grid_final, compression='gzip')
                if 'metadata' in g:
                    src.copy(g['metadata'], grp, 'metadata')
            except Exception as e:
                print(f"Error processing {key}: {e}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2:
        preprocess_to_grid(sys.argv[1], sys.argv[2])
    else:
        print("Usage: python preprocess.py <input.h5> <output.h5>")
