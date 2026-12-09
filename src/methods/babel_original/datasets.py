import numpy as np
import torch
from scipy import sparse
from torch.utils.data import Dataset
from anndata import AnnData

from .chrom_utils import get_chrom_groups, get_chrom_split_features
from .preprocessing import binarize_k4_counts, clip_rna_input, get_size_norm_counts, normalize_count_table


def _row_tensor(matrix, i):
    row = matrix[i : i + 1]
    if sparse.issparse(row):
        row = row.toarray()
    return torch.as_tensor(np.asarray(row).ravel(), dtype=torch.float32)

class K4Dataset(Dataset):
    """Provide the K4 input and target for each cell."""

    def __init__(self, adata):
        self.data_raw = adata
        self.binary_counts = binarize_k4_counts(adata.layers["counts"])
        self.chrom_groups = get_chrom_groups(adata)

    def __len__(self):
        return self.data_raw.n_obs

    def __getitem__(self, i):
        features = _row_tensor(self.binary_counts, i)
        k4 = get_chrom_split_features(features, self.chrom_groups)
        return k4, k4


class RNADataset(Dataset):
    """Provide the RNA input and target for each cell."""

    def __init__(self, adata):
        self.data_raw = AnnData(
            X=adata.layers["counts"].copy(),
            obs=adata.obs.copy(),
            var=adata.var.copy(),
        )
        normalize_count_table(self.data_raw)
        clip_rna_input(self.data_raw)
        self.size_norm_counts = get_size_norm_counts(self.data_raw)

    def __len__(self):
        return self.data_raw.n_obs

    def __getitem__(self, i):
        rna_input = _row_tensor(self.data_raw.X, i)
        rna_target = _row_tensor(self.size_norm_counts.X, i)
        return rna_input, rna_target
