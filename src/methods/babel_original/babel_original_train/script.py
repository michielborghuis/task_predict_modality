import sys
import anndata as ad

## VIASH START
par = {
    "input_train_mod1": "train_mod1.h5ad",
    "input_train_mod2": "train_mod2.h5ad",
}
meta = {"resources_dir": "src/methods"}
## VIASH END

sys.path.insert(0, meta["resources_dir"])

from babel_original.datasets import K4Dataset, RNADataset, PairedDataset
from babel_original.split import get_leiden_labels, split_paired_dataset


adata_k4 = ad.read_h5ad(par["input_train_mod1"])
adata_rna = ad.read_h5ad(par["input_train_mod2"])

k4_dataset = K4Dataset(adata_k4)
rna_dataset = RNADataset(adata_rna)
paired_dataset = PairedDataset(rna_dataset, k4_dataset, flat_mode=True)

cluster_labels = get_leiden_labels(rna_dataset.size_norm_counts)
train_dataset, valid_dataset = split_paired_dataset(paired_dataset, cluster_labels)
