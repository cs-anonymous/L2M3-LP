"""Fit the selected CompGCN with three cumulative graph-kernel inputs."""

import argparse
import json
from collections import defaultdict

import torch

from benchmark_filtered_doi import FILTERED_GRAPH, RESULT_DIR, load_split
from mof_structure_spectrum import OUTPUT, prepare
from refine_mof_models import run
from train_compgcn_pytorch import read_triples


def kernel_input(triples, mofs, depth):
    elements = defaultdict(set)
    for head, relation, tail in triples:
        if head.startswith("B") and relation == "hasKernel" and tail.startswith("K1"):
            elements[head].add(tail)
    direct_elements = {
        (head, "hasKernel", element)
        for head, relation, bond in triples
        if head in mofs and relation == "hasBond"
        for element in elements.get(bond, ())
    }
    if {head for head, _, _ in direct_elements} != mofs:
        raise ValueError("Some MOFs have no K1 reachable through their Bond nodes")
    excluded = tuple(f"K{level}" for level in range(depth + 1, 4))
    return sorted(
        direct_elements
        | {
            (head, relation, tail)
            for head, relation, tail in triples
            if not (head.startswith(excluded) or tail.startswith(excluded))
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    seed = 42
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")

    reference = json.loads((OUTPUT / f"compgcn_seed{seed}.json").read_text())
    config = reference["config"]
    epochs = reference["validation"]["epoch"]
    _, _, _, train, test = load_split()
    mofs = train | test
    triples = kernel_input(
        read_triples(FILTERED_GRAPH / "triples.tsv"), mofs, args.depth
    )
    output = RESULT_DIR / "compgcn_kernel_ablation" / f"depth_{args.depth}"
    # Match the spectral features to the same kernel input used for message passing.
    prepare(
        torch.device(args.device),
        output,
        triples=triples,
        powers=(1, 3) if config["power"] == "both" else (config["power"],),
        seed=seed,
    )
    result = run(
        "compgcn", config, args.device, seed, epochs, triples=triples, output=output
    )
    assert (
        result["covered"] == reference["covered"]
        and result["test_edges"] == reference["test_edges"]
    )
    result["kernel_depth"] = args.depth
    result["mof_kernel_edges"] = {
        f"K{level}": sum(
            h in mofs and r == "hasKernel" and t.startswith(f"K{level}")
            for h, r, t in triples
        )
        for level in range(1, args.depth + 1)
    }
    (output / "compgcn_seed42.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
