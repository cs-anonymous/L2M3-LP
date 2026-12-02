"""Compute unsupervised MOF node features from the filtered graph's structural incidence."""

import argparse
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
import torch

from benchmark_filtered_doi import FILTERED_GRAPH, RESULT_DIR, load_split
from train_compgcn_pytorch import read_triples

OUTPUT = RESULT_DIR / "mrr_refinement"


def prepare(device, output, *, triples=None, powers=(1, 3), seed=17, heads=None):
    if heads is None:
        _, _, _, train, test = load_split()
        heads = train | test
    heads = sorted(heads)
    indices = {h: i for i, h in enumerate(heads)}
    groups = defaultdict(list)
    if triples is None:
        triples = read_triples(FILTERED_GRAPH / "triples.tsv")
    for h, r, t in triples:
        if h in indices and r in {"hasKernel", "hasBond"}:
            groups[r].append((indices[h], t))
    grams = {}
    for r, edges in groups.items():
        cols = {t: i for i, t in enumerate(sorted({t for _, t in edges}))}
        row, col = zip(*[(h, cols[t]) for h, t in edges])
        x = csr_matrix(
            (np.ones(len(row), dtype=np.float32), (row, col)),
            shape=(len(heads), len(cols)),
        )
        idf = 1 + np.log((1 + len(heads)) / (1 + np.asarray(x.sum(0)).ravel()))
        weighted = x.multiply(np.sqrt(idf)).tocsr()
        intersection = torch.from_numpy((weighted @ weighted.T).toarray()).to(device)
        size = intersection.diagonal().clone()
        grams[r] = intersection / (
            size[:, None] + size[None, :] - intersection
        ).clamp_min(1e-8)
    # Kernel PCA. Separate linear and more localized spectra; no synthesis labels enter this calculation.
    gram = 0.95 * grams["hasKernel"] + 0.05 * grams["hasBond"]
    output.mkdir(exist_ok=True, parents=True)
    for power in powers:
        k = gram.pow(power)
        avg = k.mean(0)
        k = k - avg[:, None] - avg[None, :] + avg.mean()
        torch.manual_seed(seed)
        q = torch.randn(len(heads), 800, device=device)
        for _ in range(4):
            q = torch.linalg.qr(k @ q, mode="reduced")[0]
        eig, vectors = torch.linalg.eigh(q.T @ k @ q)
        z = (q @ vectors[:, -768:].flip([1])) * eig[-768:].flip([0]).clamp_min(0).sqrt()
        np.save(output / f"spectrum{power}.npy", z.cpu().numpy())
    (output / "heads.txt").write_text("\n".join(heads) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    prepare(torch.device(args.device), OUTPUT)
