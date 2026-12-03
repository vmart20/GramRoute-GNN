import os

import numpy as np
import torch

from utils import index_to_mask

DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

HETEROPHILOUS_DATASETS = {'amazon_ratings', 'roman_empire', 'minesweeper', 'questions'}
AMAZON_DATASETS = {'computers': ('Computers', 'amazon-computer'), 'photo': ('Photo', 'amazon-photo')}
COAUTHOR_DATASETS = {'cs': ('CS', 'coauthor-cs'), 'physics': ('Physics', 'coauthor-physics')}


def _apply_fixed_split(data, split_name):
    """Attach the fixed train/valid/test split from ``data/splits/``."""
    idx = np.load(os.path.join(DATA_ROOT, 'splits', f'{split_name}_split.npz'))
    n = data.num_nodes
    data.train_mask = index_to_mask(torch.from_numpy(idx['train']).long(), n)
    data.val_mask = index_to_mask(torch.from_numpy(idx['valid']).long(), n)
    data.test_mask = index_to_mask(torch.from_numpy(idx['test']).long(), n)
    return data


def load_dataset(dataset_name):
    """Load (and download on first use) a dataset. Returns ``(data, num_classes)``."""
    if dataset_name in HETEROPHILOUS_DATASETS:
        from torch_geometric.datasets import HeterophilousGraphDataset
        dataset = HeterophilousGraphDataset(root=os.path.join(DATA_ROOT, 'heterophilous'), name=dataset_name)
        return dataset[0], dataset.num_classes
    if dataset_name in AMAZON_DATASETS:
        from torch_geometric.datasets import Amazon
        name, split_name = AMAZON_DATASETS[dataset_name]
        dataset = Amazon(root=os.path.join(DATA_ROOT, 'amazon'), name=name)
    elif dataset_name in COAUTHOR_DATASETS:
        from torch_geometric.datasets import Coauthor
        name, split_name = COAUTHOR_DATASETS[dataset_name]
        dataset = Coauthor(root=os.path.join(DATA_ROOT, 'coauthor'), name=name)
    else:
        raise ValueError(f"Unknown dataset '{dataset_name}'.")
    return _apply_fixed_split(dataset[0], split_name), dataset.num_classes
