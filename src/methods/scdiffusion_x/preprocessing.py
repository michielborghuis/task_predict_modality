import scanpy as sc
from anndata import AnnData
from mudata import MuData


def prepare_k4_counts(adata_k4):
    """Binarize K4 counts for scDiffusion-X."""
    return (adata_k4.layers["counts"] > 0).astype("float32")


def get_leiden_labels(rna):
    """Get Leiden clusters for scDiffusion-X size factor estimation."""
    data = rna.copy()

    # Use the same clustering steps as in our BABEL implementation.
    sc.pp.normalize_total(data)
    sc.pp.log1p(data, chunked=True, chunk_size=10000)
    sc.pp.pca(data)
    sc.pp.neighbors(data, n_neighbors=15)
    sc.tl.leiden(data, resolution=1.5, random_state=0, n_iterations=2)

    return data.obs["leiden"].copy()


def prepare_training_data(adata_k4, adata_rna):
    """Prepare paired K4 and RNA data for scDiffusion-X."""

    if not adata_k4.obs_names.is_unique or not adata_rna.obs_names.is_unique:
        raise ValueError("Cell IDs must be unique")

    if list(adata_k4.obs_names) != list(adata_rna.obs_names):
        raise ValueError("K4 and RNA must have the same cells in the same order")

    k4 = AnnData(
        X=prepare_k4_counts(adata_k4),
        obs=adata_k4.obs[[]].copy(),
        var=adata_k4.var[[]].copy(),
    )

    # Avoid overlapping feature names in MuData.
    k4.var_names = "K4_" + k4.var_names

    rna = AnnData(
        X=adata_rna.layers["counts"].astype("float32"),
        obs=adata_rna.obs[[]].copy(),
        var=adata_rna.var[[]].copy(),
    )

    rna.obs["leiden"] = get_leiden_labels(rna)

    # scDiffusion-X expects the chromatin data under "atac".
    return MuData({"rna": rna, "atac": k4})


def split_training_data(mdata):
    """Use Leiden cluster 0 for internal validation."""
    labels = mdata["rna"].obs["leiden"]

    if labels.isna().any():
        raise ValueError("Missing Leiden labels")

    valid = (labels == "0").to_numpy()

    if not valid.any() or valid.all():
        raise ValueError("Empty training or validation set")

    train_data = mdata[~valid, :].copy()
    valid_data = mdata[valid, :].copy()

    return train_data, valid_data
