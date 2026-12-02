"""Compare the selected CompGCN on nested DOI training subsets and fixed queries."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict

import numpy as np
import torch

from benchmark_filtered_doi import FILTERED_GRAPH, RESULT_DIR, load_split
from compare_compgcn_kernels import kernel_input
from compare_refined_mof import by_paper, ranks, targets
from make_ablation_splits import choose_doi_groups
from mof_structure_spectrum import prepare
from refine_mof_models import run
from train_compgcn_pytorch import MODES, TARGET_RELATIONS, read_csv, read_triples
from train_path_ranker import synthesis_labels

SIZES = (2000, 4000, 6000)
SEED = 42
OUTPUT = RESULT_DIR / "compgcn_training_sizes"
REFERENCE = RESULT_DIR / "compgcn_kernel_ablation" / "depth_3" / "compgcn_seed42.json"


TAIL_TYPES = {
    "hasMetal": "Precursor",
    "hasLinker": "Precursor",
    "hasSolvent": "Precursor",
    "hasSolution": "Precursor",
    "hasOtherPrecursor": "Precursor",
    "hasMethod": "Method",
    "hasOperation": "Operation",
    "hasTemperatureRange": "TemperatureRange",
    "hasTimeRange": "TimeRange",
}


def graph_candidates():
    nodes_by_type = defaultdict(list)
    for node in read_csv(FILTERED_GRAPH / "nodes.csv"):
        nodes_by_type[node["type"]].append(node["id"])
    return {r: sorted(nodes_by_type[TAIL_TYPES[r]]) for r in TARGET_RELATIONS}


def training_subsets(dois, train):
    groups = defaultdict(set)
    for head in train:
        groups[dois[head]].add(head)
    order = sorted(groups)
    random.Random(SEED).shuffle(order)
    selected = set()
    subsets = {}
    for size in SIZES[:-1]:
        increment = size - sum(len(groups[doi]) for doi in selected)
        next_groups = choose_doi_groups(
            [doi for doi in order if doi not in selected], groups, increment
        )
        selected.update(next_groups)
        subsets[size] = set().union(*(groups[doi] for doi in selected))
        assert len(subsets[size]) == size
    subsets[SIZES[-1]] = train
    assert subsets[2000] < subsets[4000] < subsets[6000]
    return subsets


def train_size(
    size, subset, test, all_mofs, dois, triples, candidates, device, reference
):
    output = OUTPUT / f"train_{size}"
    config = reference["config"]
    epochs = reference["trace"][-1]["epoch"]
    heads = subset | test
    # The encoder consumes MOF-adjacent context. K1 was resolved through Bond
    # before restricting the graph to these outgoing edges.
    context = [(h, r, t) for h, r, t in triples if h in heads and r in MODES["SP"]]
    selected_edges = [
        (h, r, t) for h, r, t in triples if h in subset and r in TARGET_RELATIONS
    ]
    test_edges = [
        (h, r, t) for h, r, t in triples if h in test and r in TARGET_RELATIONS
    ]
    prepare(
        torch.device(device),
        output,
        triples=context,
        heads=all_mofs,
        powers=(config["power"],),
        seed=SEED,
    )
    result = run(
        "compgcn",
        config,
        device,
        SEED,
        epochs,
        triples=context + selected_edges + test_edges,
        output=output,
        training_mofs=subset,
        candidates=candidates,
    )
    assert result["covered"] == result["test_edges"] == len(test_edges)
    result.update(
        train_mofs=size,
        train_dois=len({dois[h] for h in subset}),
        train_synthesis_edges=len(selected_edges),
        train_context_by_relation=Counter(r for h, r, _ in context if h in subset),
        test_context_by_relation=Counter(r for h, r, _ in context if h in test),
        optimizer_steps=epochs * ((size + config["batch"] - 1) // config["batch"]),
    )
    (output / "compgcn_seed42.json").write_text(json.dumps(result, indent=2) + "\n")


def compare(subsets, test, dois, triples, candidates, reference):
    labels = synthesis_labels(triples)
    test_heads = sorted(test)
    papers, groups = np.unique([dois[head] for head in test_heads], return_inverse=True)
    all_test_edges = {(h, r, t) for h in test for r, t in labels[h]}
    assert all_test_edges == set(read_triples(RESULT_DIR / "test_synthesis.tsv"))
    assert len(papers) == 407 and len(all_test_edges) == 7686
    gold = targets(labels, test_heads, candidates)
    records, relation_rows, reciprocal_ranks = [], [], {}
    for size in SIZES:
        output = OUTPUT / f"train_{size}"
        result = json.loads((output / "compgcn_seed42.json").read_text())
        assert (output / "heads.txt").read_text().splitlines() == sorted(
            subsets[6000] | test
        )
        checkpoint = torch.load(
            output / "compgcn_seed42.pt", map_location="meta", weights_only=True
        )
        assert checkpoint["candidates"] == candidates
        assert checkpoint["config"] == reference["config"]
        assert checkpoint["epochs"] == reference["trace"][-1]["epoch"]
        assert checkpoint["seed"] == SEED
        with np.load(output / "compgcn_seed42_scores.npz") as scores:
            assert all(
                scores[r].shape == (len(test), len(candidates[r]))
                for r in TARGET_RELATIONS
            )
            counts, rr, hits = by_paper(ranks(scores), gold, groups)
        test_counts = counts.sum(0)
        mrr = rr.sum(0) / test_counts
        hits_at_1 = hits.sum(0) / test_counts
        np.testing.assert_allclose(
            mrr, [result["relations"][r]["mrr"] for r in TARGET_RELATIONS], atol=1e-10
        )
        np.testing.assert_allclose(
            hits_at_1,
            [result["relations"][r]["hits_at_1"] for r in TARGET_RELATIONS],
            atol=1e-10,
        )
        assert (
            int(test_counts.sum())
            == result["covered"]
            == result["test_edges"]
            == len(all_test_edges)
        )
        assert result["train_synthesis_edges"] == sum(
            len(labels[h]) for h in subsets[size]
        )
        records.append(
            dict(
                train_mofs=size,
                train_dois=result["train_dois"],
                train_synthesis_edges=result["train_synthesis_edges"],
                train_context_edges=sum(result["train_context_by_relation"].values()),
                optimizer_steps=result["optimizer_steps"],
                test_edges=len(all_test_edges),
                macro_mrr=mrr.mean(),
                macro_hits_at_1=hits_at_1.mean(),
            )
        )
        for i, r in enumerate(TARGET_RELATIONS):
            relation_rows.append(
                dict(
                    train_mofs=size,
                    relation=r,
                    candidates=len(candidates[r]),
                    test_edges=int(test_counts[i]),
                    mrr=mrr[i],
                    hits_at_1=hits_at_1[i],
                )
            )
        reciprocal_ranks[size] = rr

    bootstrap = np.random.default_rng(SEED).multinomial(
        len(papers), np.full(len(papers), 1 / len(papers)), size=2000
    )
    deltas = []
    for smaller, larger in zip(SIZES, SIZES[1:]):
        difference = reciprocal_ranks[larger] - reciprocal_ranks[smaller]
        samples = ((bootstrap @ difference) / (bootstrap @ counts)).mean(1)
        deltas.append(
            dict(
                from_mofs=smaller,
                to_mofs=larger,
                delta_macro_mrr=(difference.sum(0) / test_counts).mean(),
                ci_95=np.quantile(samples, [0.025, 0.975]).tolist(),
            )
        )
    for name, rows in (
        ("comparison.csv", records),
        ("per_relation.csv", relation_rows),
    ):
        with (OUTPUT / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    with (OUTPUT / "training_subsets.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("mof_id", "doi", "first_training_size"))
        previous = set()
        for size in SIZES:
            writer.writerows(
                (h, dois[h], size) for h in sorted(subsets[size] - previous)
            )
            previous = subsets[size]
    (OUTPUT / "paired_doi_mrr.json").write_text(json.dumps(deltas, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--size", type=int, choices=SIZES, help="Omit to summarize completed runs."
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    split, _, _, train, test = load_split()
    dois = {row["mof_id"]: row["doi"].strip().lower() for row in split}
    subsets = training_subsets(dois, train)
    triples = read_triples(FILTERED_GRAPH / "triples.tsv")
    reference = json.loads(REFERENCE.read_text())
    candidates = graph_candidates()
    if args.size is None:
        compare(subsets, test, dois, triples, candidates, reference)
    else:
        context = kernel_input(triples, train | test, 3)
        train_size(
            args.size,
            subsets[args.size],
            test,
            train | test,
            dois,
            context,
            candidates,
            args.device,
            reference,
        )
