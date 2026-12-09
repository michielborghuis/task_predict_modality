import numpy as np
import torch
from scipy import sparse
from torch.utils.data import Dataset

from .chrom_utils import get_chrom_groups, get_chrom_split_features
from .preprocessing import binarize_k4_counts


class K4Dataset(Dataset):
    """Provide the K4 input and target for each cell."""

    def __init__(self, adata):
        self.data_raw = adata
        self.binary_counts = binarize_k4_counts(adata.layers["counts"])
        self.chrom_groups = get_chrom_groups(adata)

    def __len__(self):
        return self.data_raw.n_obs

    def __getitem__(self, i):
        row = self.binary_counts[i : i + 1]
        if sparse.issparse(row):
            row = row.toarray()
        features = torch.as_tensor(np.asarray(row).ravel(), dtype=torch.float32)
        k4 = get_chrom_split_features(features, self.chrom_groups)
        return k4, k4
