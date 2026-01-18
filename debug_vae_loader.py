import torch
from src.data.dataset import MeshDataset
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

def pad_collate(batch):
    pos_list = [item[0] for item in batch]
    feat_list = [item[1] for item in batch]
    # prompt_list = [item[2] for item in batch] 
    
    pos_padded = pad_sequence(pos_list, batch_first=True, padding_value=0.0)
    feat_padded = pad_sequence(feat_list, batch_first=True, padding_value=0.0)
    lengths = torch.tensor([len(p) for p in pos_list])
    max_len = pos_padded.size(1)
    mask = torch.arange(max_len).expand(len(lengths), max_len) < lengths.unsqueeze(1)
    return pos_padded, feat_padded, mask

def test():
    dataset = MeshDataset("train_downsampled_labeled.h5")
    print(f"Dataset len: {len(dataset)}")
    
    # Check one item
    item = dataset[0]
    print(f"Item types: {[type(x) for x in item]}")
    
    loader = DataLoader(dataset, batch_size=4, collate_fn=pad_collate)
    for batch in loader:
        print("Batch loaded")
        pos, x, mask = batch
        print(f"Pos: {pos.shape}, X: {x.shape}, Mask: {mask.shape}")
        break

if __name__ == "__main__":
    test()
