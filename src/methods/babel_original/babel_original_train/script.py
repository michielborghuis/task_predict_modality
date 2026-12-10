import sys
import anndata as ad
import torch
from skorch.helper import predefined_split
import skorch.callbacks
import pickle

## VIASH START
par = {
    "input_train_mod1": "train_mod1.h5ad",
    "input_train_mod2": "train_mod2.h5ad",
    "hidden": 16,
    "lossweight": 1.33,
    "optim": "adam",
    "lr": 0.01,
    "batchsize": 512,
    "max_epochs": 3,
    "seed": 182822,
    "earlystop": 25,
    "output": "model.pkl",
}
meta = {"resources_dir": "src/methods"}
## VIASH END

sys.path.insert(0, meta["resources_dir"])

from babel_original.datasets import K4Dataset, RNADataset, PairedDataset
from babel_original.split import get_leiden_labels, split_paired_dataset
from babel_original import activations, losses, model, model_utils


adata_k4 = ad.read_h5ad(par["input_train_mod1"])
adata_rna = ad.read_h5ad(par["input_train_mod2"])

k4_dataset = K4Dataset(adata_k4)
rna_dataset = RNADataset(adata_rna)
paired_dataset = PairedDataset(rna_dataset, k4_dataset, flat_mode=True)

cluster_labels = get_leiden_labels(rna_dataset.size_norm_counts)
train_dataset, valid_dataset = split_paired_dataset(paired_dataset, cluster_labels)

n_genes = rna_dataset.data_raw.n_vars
chrom_counts = [len(indices[0]) for indices in k4_dataset.chrom_groups.values()]

OPTIMIZER_DICT = {
    "adam": torch.optim.Adam,
    "rmsprop": torch.optim.RMSprop,
}

spliced_net = model.SplicedAutoEncoderSkorchNet(
    module=model.AssymSplicedAutoEncoder,
    module__hidden_dim=par["hidden"],
    module__input_dim1=n_genes,
    module__input_dim2=chrom_counts,
    module__final_activations1=[
        activations.Exp(),
        activations.ClippedSoftplus(),
    ],
    module__final_activations2=torch.nn.Sigmoid(),
    module__flat_mode=True,
    module__seed=par["seed"],
    lr=par["lr"],
    criterion=losses.QuadLoss,
    criterion__loss2=losses.BCELoss,
    criterion__loss2_weight=par["lossweight"],
    criterion__record_history=True,
    optimizer=OPTIMIZER_DICT[par["optim"]],
    iterator_train__shuffle=True,
    device="cuda" if torch.cuda.is_available() else "cpu",
    batch_size=par["batchsize"],
    max_epochs=par["max_epochs"],
        callbacks=[
        skorch.callbacks.EarlyStopping(patience=par["earlystop"]),
        skorch.callbacks.LRScheduler(
            policy=torch.optim.lr_scheduler.ReduceLROnPlateau,
            monitor="train_loss",
            **model_utils.REDUCE_LR_ON_PLATEAU_PARAMS,
        ),
        skorch.callbacks.GradientNormClipping(gradient_clip_value=5),
        skorch.callbacks.Checkpoint(
            dirname="checkpoints",
            fn_prefix="net_",
            monitor="valid_loss_best",
        ),
    ],
    train_split=predefined_split(valid_dataset),
)

spliced_net.fit(train_dataset, y=None)

# Use the weights saved at the lowest validation loss.
best_weights = torch.load(
    "checkpoints/net_params.pt", map_location="cpu", weights_only=True
)

bundle = {
    "state_dict": best_weights,
    "hidden_dim": par["hidden"],
    "n_genes": n_genes,
    "chrom_counts": chrom_counts,
    "chrom_groups": k4_dataset.chrom_groups,
    "k4_var_names": list(adata_k4.var_names),
    "rna_var_names": list(adata_rna.var_names),
    "size_factor_median": float(rna_dataset.data_raw.uns["median_counts"]),
}

with open(par["output"], "wb") as f:
    pickle.dump(bundle, f, protocol=4)
