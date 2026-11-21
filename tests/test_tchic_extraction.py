"""Simple extraction test, written with AI assistance."""
import runpy
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]


def create_inputs(folder):
    # Raw and filtered data deliberately use different orders.
    counts = np.array([
        [1, 99, 2],   # train
        [3, 99, 4],   # final holdout
        [5, 99, 6],   # validation
    ], dtype=np.int32)

    raw = ad.AnnData(
        obs=pd.DataFrame(index=["train_cell", "holdout_cell", "val_cell"]),
        var=pd.DataFrame(index=["gene_a", "extra_gene", "gene_b"]),
        layers={
            "chic_counts": sparse.csr_matrix(counts),
            "unspliced": sparse.csr_matrix(counts * 10),
        },
    )
    raw.write_h5ad(folder / "raw.h5ad")

    filtered = ad.AnnData(
        obs=pd.DataFrame(
            {
                "sample": ["plate_val", "plate_test", "plate_train"],
                "mark": ["H3K4me3"] * 3,
                "barcode_nla": ["v", "h", "t"],
            },
            index=["val_cell", "holdout_cell", "train_cell"],
        ),
        var=pd.DataFrame(index=["gene_b", "gene_a"]),
    )
    filtered.write_h5ad(folder / "filtered.h5ad")

    annotations = ad.AnnData(
        obs=pd.DataFrame(
            {
                "sample": [
                    "PZ-MB-TChIC-plate_train",
                    "PZ-MB-TChIC-plate_val",
                    "PZ-MB-TChIC-plate_test",
                ],
                "mark": ["H3K4me3"] * 3,
                "barcode": ["t", "v", "h"],
                "celltype": ["type_train", "type_val", "type_holdout"],
                "celltype_general": ["gastruloid"] * 3,
                "lineage": ["mesoderm"] * 3,
            },
            index=["annotation_t", "annotation_v", "annotation_h"],
        ),
    )
    annotations.write_h5ad(folder / "annotations.h5ad")

    pd.DataFrame({
        "sample": ["plate_train", "plate_val", "plate_test"],
        "mark": ["H3K4me3"] * 3,
        "split": ["train", "validation", "test"],
    }).to_csv(folder / "split.csv", index=False)


def check_outputs(folder):
    for number, modality, factor in [(1, "H3K4me3", 1), (2, "GEX", 10)]:
        data = ad.read_h5ad(folder / f"mod{number}.h5ad")

        assert list(data.obs_names) == ["val_cell", "train_cell"]
        assert list(data.var_names) == ["gene_b", "gene_a"]
        assert list(data.obs["is_train"]) == ["validation", "train"]
        assert list(data.obs["sample"]) == ["plate_val", "plate_train"]
        assert list(data.obs["cell_type"]) == ["type_val", "type_train"]
        assert list(data.obs["celltype_general"]) == ["gastruloid"] * 2
        assert list(data.obs["lineage"]) == ["mesoderm"] * 2
        assert data.uns["modality"] == modality
        assert data.uns["normalization_id"] == "raw_counts"

        expected = np.array([[6, 5], [2, 1]]) * factor
        np.testing.assert_array_equal(
            data.layers["counts"].toarray(), expected
        )


def main():
    extract = runpy.run_path(
        str(ROOT / "src/data_processors/prepare_tchic_input/script.py")
    )["build_inputs"]

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        create_inputs(folder)
        extract({
            "input_raw": str(folder / "raw.h5ad"),
            "input_filtered": str(folder / "filtered.h5ad"),
            "input_annotations": str(folder / "annotations.h5ad"),
            "input_split": str(folder / "split.csv"),
            "mark": "H3K4me3",
            "output_mod1": str(folder / "mod1.h5ad"),
            "output_mod2": str(folder / "mod2.h5ad"),
        })
        check_outputs(folder)

    print("Extraction test passed.")


if __name__ == "__main__":
    main()