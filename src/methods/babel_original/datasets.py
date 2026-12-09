import logging

import numpy as np
import torch
from scipy import sparse
from torch.utils.data import Dataset
from anndata import AnnData
from typing import List

from .chrom_utils import get_chrom_groups, get_chrom_split_features
from .preprocessing import binarize_k4_counts, clip_rna_input, get_size_norm_counts, normalize_count_table


def _row_tensor(matrix, i):
    row = matrix[i : i + 1]
    if sparse.issparse(row):
        row = row.toarray()
    return torch.as_tensor(np.asarray(row).ravel(), dtype=torch.float32)

def obs_names_from_dataset(dset):
    return list(dset.data_raw.obs_names)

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


class SplicedDataset(Dataset):
    """
    Combines two datasets into one, where the first denotes X and the second denotes Y.
    A spliced datset indicates that the inputs of x should predict the outputs of y.
    Tries to match var names when possible

    Flat mode also assumes that the input datasets are also flattened/catted
    """

    def __init__(self, dataset_x, dataset_y, flat_mode: bool = False):
        assert isinstance(
            dataset_x, Dataset
        ), f"Bad type for dataset_x: {type(dataset_x)}"
        assert isinstance(
            dataset_y, Dataset
        ), f"Bad type for dataset_y: {type(dataset_y)}"
        assert len(dataset_x) == len(dataset_y), "Mismatched length"
        self.flat_mode = flat_mode

        self.obs_names = None
        x_obs_names = obs_names_from_dataset(dataset_x)
        y_obs_names = obs_names_from_dataset(dataset_y)
        if x_obs_names is not None and y_obs_names is not None:
            logging.info("Checking obs names for two input datasets")
            for i, (x, y) in enumerate(zip(x_obs_names, y_obs_names)):
                if x != y:
                    raise ValueError(
                        f"Datasets have a different label at the {i}th index: {x} {y}"
                    )
            self.obs_names = list(x_obs_names)
        elif x_obs_names is not None:
            self.obs_names = x_obs_names
        elif y_obs_names is not None:
            self.obs_names = y_obs_names
        else:
            raise ValueError("Both components of combined dataset appear to be dummy")

        self.dataset_x = dataset_x
        self.dataset_y = dataset_y

    def get_feature_labels(self) -> List[str]:
        """Return the names of the combined features"""
        return list(self.dataset_x.data_raw.var_names) + list(
            self.dataset_y.data_raw.var_names
        )

    def get_obs_labels(self) -> List[str]:
        """Return the names of each example"""
        return self.obs_names

    def __len__(self):
        return len(self.dataset_x)

    def __getitem__(self, i):
        """Assumes both return a single output"""
        pair = (self.dataset_x[i][0], self.dataset_y[i][1])
        if self.flat_mode:
            raise NotImplementedError(f"Flat mode is not defined for spliced dataset")
        return pair


class PairedDataset(SplicedDataset):
    """
    Combines two datasets into one, where input is now (x1, x2) and
    output is (y1, y2). A Paired dataset simply combines x and y
    by returning the x input and y input as a tuple, and the x output
    and y output as a tuple, and does not "cross" between the datasets
    """

    # Inherits the init from SplicedDataset since we're doing the same thing - recording
    # the two different datasets
    def __getitem__(self, i):
        x1 = self.dataset_x[i]
        x2 = self.dataset_y[i]
        x_pair = (x1[0], x2[0])
        y_pair = (x1[1], x2[1])
        if not self.flat_mode:
            return x_pair, y_pair
        else:
            retval = torch.cat(x_pair), torch.cat(y_pair)
            return retval
