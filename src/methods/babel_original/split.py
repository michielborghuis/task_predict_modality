import scanpy as sc
from torch.utils.data import Subset


def get_leiden_labels(size_norm_counts):
    """Get Leiden labels from size normalized RNA counts."""
    rna = size_norm_counts.copy()
    sc.pp.log1p(rna, chunked=True, copy=False, chunk_size=10000)

    # Clustering steps from BABEL's preprocess_anndata.
    sc.pp.pca(rna)
    sc.pp.neighbors(rna, use_rep=None, n_neighbors=15, n_pcs=None)
    sc.tl.leiden(rna, resolution=1.5, random_state=0, n_iterations=2)
    return rna.obs["leiden"].copy()

def get_train_valid_indices(cluster_labels):
    """Use Leiden cluster 0 for validation and all other clusters for training."""
    train_idx, valid_idx = [], []
    for i, label in enumerate(cluster_labels):
        if label == "0":
            valid_idx.append(i)
        else:
            train_idx.append(i)

    assert train_idx, "Got empty training split"
    assert valid_idx, "Got empty validation split"
    return train_idx, valid_idx

def split_paired_dataset(paired_dataset, cluster_labels):
    """Split paired RNA and K4 cells into training and validation subsets."""
    if cluster_labels.index.tolist() != paired_dataset.get_obs_labels():
        raise ValueError("Cluster labels and paired dataset have different cell IDs or order")

    train_idx, valid_idx = get_train_valid_indices(cluster_labels)
    return Subset(paired_dataset, train_idx), Subset(paired_dataset, valid_idx)
