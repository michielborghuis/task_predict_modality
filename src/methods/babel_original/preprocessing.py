import logging

import numpy as np
import scanpy as sc
from anndata import AnnData
from scipy.sparse import csr_matrix

def binarize_k4_counts(counts):
    binary = counts.copy()
    # Same binarization as in BABEL's SingleCellDataset.
    binary[binary.nonzero()] = 1
    return binary

def normalize_count_table(
    x: AnnData,
    size_factors: bool = True,
    log_trans: bool = True,
    normalize: bool = True,
) -> AnnData:
    """
    Normalize the count table using method described in DCA paper, performing operations IN PLACE
    rows correspond to cells, columns correspond to genes (n_obs x n_vars)
    s_i is the size factor per cell, total number of counts per cell divided by median of total counts per cell
    x_norm = zscore(log(diag(s_i)^-1 X + 1))

    Reference:
    https://github.com/theislab/dca/blob/master/dca/io.py

    size_factors - calculate and normalize by size factors
    top_n - retain only the top n features with largest variance after size factor normalization
    normalize - zero mean and unit variance
    log_trans - log1p scale data
    """
    assert isinstance(x, AnnData)
    if log_trans or size_factors or normalize:
        x.raw = x.copy()  # Store the original counts as .raw
    # else:
    #     x.raw = x
    if size_factors:
        logging.info("Computing size factors")
        n_counts = np.squeeze(
            np.array(x.X.sum(axis=1))
        )  # Number of total counts per cell
        # Normalizes each cell to total count equal to the median of total counts pre-normalization
        sc.pp.normalize_total(x, inplace=True)
        # The normalized values multiplied by the size factors give the original counts
        x.obs["size_factors"] = n_counts / np.median(n_counts)
        x.uns["median_counts"] = np.median(n_counts)
        logging.info(f"Found median counts of {x.uns['median_counts']}")
        logging.info(f"Found maximum counts of {np.max(n_counts)}")
    else:
        x.obs["size_factors"] = 1.0
        x.uns["median_counts"] = 1.0

    if log_trans:  # Natural logrithm
        logging.info("Log transforming data")
        sc.pp.log1p(
            x,
            chunked=True,
            copy=False,
            chunk_size=100000,
        )

    if normalize:
        logging.info("Normalizing data to zero mean unit variance")
        sc.pp.scale(x, zero_center=True, copy=False)

    return x

def clip_rna_input(x: AnnData, clip: float = 0.5) -> None:
    """Clip the scaled RNA encoder input."""
    if clip > 0:
        assert isinstance(clip, float) and 0.0 < clip < 50.0
        logging.info(f"Clipping to {clip} percentile")
        clip_low, clip_high = np.percentile(
            x.X.flatten(), [clip, 100.0 - clip]
        )
        if clip_low == clip_high == 0:
            logging.warning("Skipping clipping, as clipping intervals are 0")
        else:
            assert clip_low < clip_high, (
                f"Got discordant values for clipping ends: {clip_low} {clip_high}"
            )
            x.X = np.clip(x.X, clip_low, clip_high)

def get_size_norm_counts(x: AnnData) -> AnnData:
    """Return size normalized RNA counts for the decoder target."""
    size_norm_counts = AnnData(
        csr_matrix(x.raw.X, copy=True),
        obs=x.obs[[]].copy(),
        var=x.var[[]].copy(),
    )
    sc.pp.normalize_total(size_norm_counts, inplace=True)
    return size_norm_counts
