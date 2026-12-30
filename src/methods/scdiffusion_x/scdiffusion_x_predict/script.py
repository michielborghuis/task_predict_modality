import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse

## VIASH START
par = {
    "input_test_mod1": "test_mod1.h5ad",
    "input_model": "model",
    "batch_size": 2000,
    "n_generations": 5,
    "output": "prediction.h5ad",
}
meta = {"resources_dir": "src/methods"}
## VIASH END

sys.path.insert(0, meta["resources_dir"])

from scdiffusion_x.preprocessing import prepare_k4_counts
from scdiffusion_x.prediction import load_models, encode_k4, predict_rna_batch


if not torch.cuda.is_available():
    raise RuntimeError("scDiffusion-X prediction requires a GPU")

device = "cuda"
print("GPU:", torch.cuda.get_device_name(0))

# Load the trained models and normalization factors.
model_dir = Path(par["input_model"])

autoencoder, model, diffusion, features = load_models(
    model_dir, device
)

with np.load(model_dir / "norm_factor.npz") as factors:
    k4_std = factors["atac_std"].item()
    rna_std = factors["rna_std"].item()

# Read and prepare the K4 measurements.
adata_k4 = ad.read_h5ad(par["input_test_mod1"])

if list(adata_k4.var_names) != features["k4_var_names"]:
    raise ValueError("K4 features must match the training features in name and order")

k4_binary = prepare_k4_counts(adata_k4)

n_cells = adata_k4.n_obs
n_genes = len(features["rna_var_names"])
batch_size = par["batch_size"]

print("Cells:", n_cells)
print("RNA genes:", n_genes)
print("Batch size:", batch_size)
print("Generations per cell:", par["n_generations"])

# Set the seed so we can reproduce the five different generations.
seed = 42
torch.manual_seed(seed)
print("Random seed:", seed)

# Predict normalized RNA expression in batches.
normalized = np.empty((n_cells, n_genes), dtype=np.float32)

for start in range(0, n_cells, batch_size):
    stop = min(start + batch_size, n_cells)

    print(f"Predicting cells {start + 1} to {stop}")

    k4_latent = encode_k4(
        k4_binary[start:stop], autoencoder, k4_std, device
    )

    rna_batch = predict_rna_batch(
        k4_latent,
        autoencoder,
        model,
        diffusion,
        rna_std,
        n_generations=par["n_generations"],
    )

    normalized[start:stop] = rna_batch.cpu().numpy()

if not np.isfinite(normalized).all():
    raise ValueError("RNA predictions contain non-finite values")

# Save predictions in the OpenProblems format.
prediction = ad.AnnData(
    obs=adata_k4.obs.copy(),
    var=pd.DataFrame(index=features["rna_var_names"]),
    layers={"normalized": sparse.csc_matrix(normalized)},
    uns={
        "dataset_id": adata_k4.uns["dataset_id"],
        "method_id": "scdiffusion_x",
    },
)

prediction.write_h5ad(par["output"], compression="gzip")

print("Prediction completed")
