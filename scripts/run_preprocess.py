import sys
import os

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from src.data.preprocess import preprocess_to_grid

if __name__ == "__main__":
    input_file = "train_downsampled_labeled.h5"
    output_file = "train_grid_128x32.h5"
    
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    if len(sys.argv) > 2:
        output_file = sys.argv[2]
        
    preprocess_to_grid(input_file, output_file)
