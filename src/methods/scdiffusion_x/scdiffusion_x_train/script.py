import sys
import tempfile
from pathlib import Path

import anndata as ad
import torch
import numpy as np
from scdiffusionX.Autoencoder.data.utils import compute_size_factor_lognorm
import json
import shutil
import hashlib
import numba

## VIASH START
par = {
    "input_train_mod1": "train_mod1.h5ad",
    "input_train_mod2": "train_mod2.h5ad",
    "max_epochs": 1,
    "test_steps": 100,
    "output": "model",
}
meta = {"resources_dir": "src/methods"}
## VIASH END

sys.path.insert(0, meta["resources_dir"])

from scdiffusion_x.preprocessing import prepare_training_data, split_training_data
from scdiffusion_x.autoencoder import train_autoencoder
from scdiffusion_x.diffusion import train_diffusion


if not torch.cuda.is_available():
    raise RuntimeError("scDiffusion-X training requires a GPU")

print("GPU:", torch.cuda.get_device_name(0))

# Read paired training data.
adata_k4 = ad.read_h5ad(par["input_train_mod1"])
adata_rna = ad.read_h5ad(par["input_train_mod2"])

# Keep the original feature names for prediction.
k4_var_names = list(adata_k4.var_names)
rna_var_names = list(adata_rna.var_names)

print("Preparing training data...")
mdata = prepare_training_data(adata_k4, adata_rna)

del adata_k4, adata_rna

train_data, valid_data = split_training_data(mdata)

print("Training cells:", train_data.n_obs)
print("Validation cells:", valid_data.n_obs)

# Check whether the internal split is the same across runs.
labels = mdata["rna"].obs["leiden"].astype(str)
valid_cells = sorted(valid_data["rna"].obs_names)

print("Numba threads:", numba.get_num_threads())
print("Clusters:", labels.nunique())
print("Validation checksum:",
      hashlib.sha256("\n".join(valid_cells).encode()).hexdigest())
print("Clustering checksum:",
      hashlib.sha256("\n".join(labels).encode()).hexdigest())

with tempfile.TemporaryDirectory(dir=".") as tmp:
    work = Path(tmp).resolve()

    train_path = work / "internal_train.h5mu"
    valid_path = work / "internal_valid.h5mu"

    train_data.write_h5mu(train_path)
    valid_data.write_h5mu(valid_path)

    del train_data, valid_data

    # Stage 1: Train the autoencoders.
    print("Training autoencoders...")

    ae_checkpoint, encoder_config = train_autoencoder(
        train_path=train_path,
        valid_path=valid_path,
        output_dir=work,
        max_epochs=par.get("max_epochs"),
    )

    # Stage 2: Train the diffusion model.
    print("Training diffusion model...")

    diffusion_checkpoint, diffusion_config, norm_factors = train_diffusion(
        train_path=train_path,
        ae_path=ae_checkpoint,
        encoder_config=encoder_config,
        output_dir=work / "diffusion",
        test_steps=par.get("test_steps"),
    )

    # Estimate RNA size factors from all benchmark training cells.
    print("Calculating RNA size factor statistics...")

    rna = mdata["rna"]
    rna.layers["X_counts"] = rna.X

    clusters = np.unique(rna.obs["leiden"])
    id2cov = {
        "leiden": dict(zip(clusters, range(len(clusters))))
    }

    means, stds = compute_size_factor_lognorm(
        rna, "X_counts", id2cov
    )

    output = Path(par["output"])
    output.mkdir(parents=True, exist_ok=True)

    np.savez(
        output / "size_factors.npz",
        clusters=clusters.astype(str),
        mean=means["leiden"].numpy(),
        sd=stds["leiden"].numpy(),
    )

    # Keep only the autoencoder weights needed for prediction.
    print("Saving trained models...")

    checkpoint = torch.load(
        ae_checkpoint,
        map_location="cpu",
        weights_only=False,
    )

    torch.save(
        {"state_dict": checkpoint["state_dict"]},
        output / "autoencoder.pt",
    )

    del checkpoint

    # Save the model settings and latent normalization factors.
    shutil.copyfile(encoder_config, output / "encoder.yaml")
    shutil.copyfile(diffusion_checkpoint, output / "diffusion.pt")
    shutil.copyfile(diffusion_config, output / "diffusion_model.yaml")
    shutil.copyfile(norm_factors, output / "norm_factor.npz")

    # Save the original feature names and order.
    features = {
        "k4_var_names": k4_var_names,
        "rna_var_names": rna_var_names,
    }

    with open(output / "features.json", "w") as f:
        json.dump(features, f)

print("Training completed")
