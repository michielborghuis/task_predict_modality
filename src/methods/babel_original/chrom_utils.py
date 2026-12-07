import collections
import numpy as np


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
