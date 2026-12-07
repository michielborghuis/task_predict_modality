import collections
import numpy as np
import torch


# Adapted from BABEL's SingleCellDataset.__get_chrom_idx.
# File layout follows OpenProblems BABEL.
def get_chrom_groups(adata):
    """Helper func for figuring out which feature indexes are on each chromosome"""
    chromosomes = sorted(
        list(set(adata.var["Chromosome"]))
    )  # Sort to guarantee consistent ordering
    chrom_to_idx = collections.OrderedDict()
    for chrom in chromosomes:
        chrom_to_idx[chrom] = np.where(adata.var["Chromosome"] == chrom)
    return chrom_to_idx

def get_chrom_split_features(features, chrom_groups, concat_outputs=True):
    """Given a cell's features, split them by chromosome, returning in chromosome-sorted order."""
    retval = tuple([features[indices] for _chrom, indices in chrom_groups.items()])
    if concat_outputs:
        retval = torch.cat(retval)
    return retval
