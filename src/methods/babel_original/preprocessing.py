def binarize_k4_counts(counts):
    binary = counts.copy()
    # Same binarization as in BABEL's SingleCellDataset.
    binary[binary.nonzero()] = 1
    return binary
