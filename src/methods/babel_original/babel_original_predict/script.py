import pickle
import sys
import torch
import numpy as np
from scipy import sparse
import pandas as pd

import anndata as ad

## VIASH START
par = {
    "input_test_mod1": "test_mod1.h5ad",
    "input_model": "model.pkl",
    "output": "prediction.h5ad",
}
meta = {"resources_dir": "src/methods"}
## VIASH END

sys.path.insert(0, meta["resources_dir"])

from babel_original.model import AssymSplicedAutoEncoder
from babel_original.chrom_utils import get_chrom_split_features
from babel_original.preprocessing import binarize_k4_counts

with open(par["input_model"], "rb") as f:
    bundle = pickle.load(f)

adata_k4 = ad.read_h5ad(par["input_test_mod1"])

if list(adata_k4.var_names) != bundle["k4_var_names"]:
    raise ValueError("K4 features must match the training features in name and order")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = AssymSplicedAutoEncoder(
    input_dim1=bundle["n_genes"],
    input_dim2=bundle["chrom_counts"],
    hidden_dim=bundle["hidden_dim"],
)
model.load_state_dict(bundle["state_dict"])
model.to(device)
model.eval()

k4_binary = binarize_k4_counts(adata_k4.layers["counts"])
chrom_groups = bundle["chrom_groups"]
chrom_counts = bundle["chrom_counts"]

rna_mean = np.empty((adata_k4.n_obs, bundle["n_genes"]), dtype=np.float32)
batch_size = 64

with torch.no_grad():
    for start in range(0, adata_k4.n_obs, batch_size):
        stop = min(start + batch_size, adata_k4.n_obs)
        batch = k4_binary[start:stop]
        if sparse.issparse(batch):
            batch = batch.toarray()
        batch = torch.as_tensor(batch, dtype=torch.float32)

        ordered = torch.stack([
            get_chrom_split_features(cell, chrom_groups, concat_outputs=True)
            for cell in batch
        ])
        k4_blocks = torch.split(ordered.to(device), chrom_counts, dim=1)

        encoded_k4 = model.encoder2(k4_blocks)
        rna_mean[start:stop] = model.decoder1(encoded_k4)[0].cpu().numpy()

# Convert BABEL's size-normalized RNA means to the benchmark's log CP10k scale.
normalized = np.log1p(rna_mean * (10_000 / bundle["size_factor_median"]))

prediction = ad.AnnData(
    obs=adata_k4.obs.copy(),
    var=pd.DataFrame(index=bundle["rna_var_names"]),
    layers={"normalized": sparse.csc_matrix(normalized)},
    uns={
        "dataset_id": adata_k4.uns["dataset_id"],
        "method_id": "babel_original",
    },
)
prediction.write_h5ad(par["output"], compression="gzip")
