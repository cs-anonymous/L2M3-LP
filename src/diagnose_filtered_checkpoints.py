"""Measure query variation and synthesis-context sensitivity on the DOI benchmark."""

import argparse
import json
from collections import defaultdict
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F

from benchmark_filtered_doi import FILTERED_GRAPH, RESULT_DIR, GRAPH_TENSORS, load_split
from rgcn import RGCN
from train_compgcn_pytorch import (
    CompGCN,
    build_graph,
    mask_query_synthesis,
    read_triples,
    read_csv,
    MODES,
    TARGET_RELATIONS,
    select_synthesis_context,
)
from train_kge import create_model, score_candidates
from train_path_ranker import evaluate, incidence


def score_summary(scores, truths, permutations, expected=None):
    metrics = {}
    permutations_mrr = []
    for rel, values in scores.items():
        tie_ids = np.zeros_like(values)
        metric = evaluate(truths[rel], values, tie_ids)
        if expected:
            assert abs(metric["mrr"] - expected[rel]["mrr"]) < 0.001, (
                rel,
                metric,
                expected[rel],
            )
        metrics[rel] = {
            **metric,
            "distinct_top1": int(np.unique(values.argmax(axis=1)).size),
        }
        permutations_mrr.append(
            mean(evaluate(truths[rel], values[p], tie_ids)["mrr"] for p in permutations)
        )
    return {
        "mrr": mean(r["mrr"] for r in metrics.values()),
        "shuffled_mrr": mean(permutations_mrr),
        "relations": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    device = torch.device(parser.parse_args().device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rows, _, _, train, test = load_split()
    test = sorted(test)
    triples = read_triples(FILTERED_GRAPH / "triples.tsv")
    train_edges = select_synthesis_context(triples, train)
    nodes = {row["id"]: row for row in read_csv(FILTERED_GRAPH / "nodes.csv")}
    graph = build_graph(
        "SP",
        rows,
        train | set(test),
        [e for e in triples if e[1] in MODES["P"]],
        [e for e in triples if e[1] in MODES["S"]],
        nodes,
        train_edges,
    )
    for key in (*GRAPH_TENSORS, "synthesis_owner"):
        graph[key] = graph[key].to(device)
    no_synthesis = mask_query_synthesis(graph, train)
    ids = torch.tensor([graph["node_map"][mof] for mof in test], device=device)
    candidates = {
        r: sorted({t for _, rel, t in train_edges if rel == r})
        for r in TARGET_RELATIONS
    }
    truths = {}
    for rel in TARGET_RELATIONS:
        test_labels = defaultdict(set)
        for h, r, t in triples:
            if r == rel:
                test_labels[h].add(t)
        truths[rel] = (
            incidence(
                [test_labels[mof] for mof in test],
                {t: i for i, t in enumerate(candidates[rel])},
            ).toarray()
            > 0
        )
    permutations = [
        np.random.default_rng(seed).permutation(len(test)) for seed in range(42, 47)
    ]

    results = {}
    with torch.inference_mode():
        for kind in ("rgcn", "compgcn", "conve", "complex"):
            ck = torch.load(
                RESULT_DIR / f"{kind}.pt", map_location="cpu", weights_only=False
            )
            expected = json.loads((RESULT_DIR / f"{kind}.json").read_text())[
                "relations"
            ]
            if kind in ("rgcn", "compgcn"):
                kwargs = dict(
                    node_count=len(graph["node_map"]),
                    type_count=graph["type_count"],
                    relation_count=graph["relation_count"],
                    identity_mask=graph["identity_mask"],
                    layer_count=ck["layers"],
                )
                assert ck["entities"] == list(graph["node_map"])
                model = (
                    RGCN(**kwargs)
                    if kind == "rgcn"
                    else CompGCN(**kwargs, forward_count=graph["forward_count"])
                ).to(device)
                model.load_state_dict(ck["state_dict"])
                model.eval()
                idx = {t: i for i, t in enumerate(ck["tail_entities"])}
                variants = {}
                for variant, msg in [
                    ("original", graph),
                    ("mask_train_synthesis", no_synthesis),
                ]:
                    encoded = model.encode(
                        *(msg[key] for key in GRAPH_TENSORS), msg["forward_count"]
                    )[ids]
                    scores = {
                        rel: model.score_all(
                            encoded,
                            i,
                            torch.tensor(
                                [idx[t] for t in candidates[rel]], device=device
                            ),
                        )
                        .cpu()
                        .numpy()
                        for i, rel in enumerate(TARGET_RELATIONS)
                    }
                    variants[variant] = score_summary(
                        scores,
                        truths,
                        permutations,
                        expected if variant == "original" else None,
                    )
                    normed = F.normalize(encoded.double(), dim=1)
                    n = len(normed)
                    variants[variant]["mean_pair_cosine"] = float(
                        (normed.sum(dim=0).square().sum() - n) / (n * (n - 1))
                    )
                    if variant == "original":
                        original_features = encoded.clone()
                    else:
                        variants[variant]["relative_feature_change"] = float(
                            (encoded - original_features).norm()
                            / original_features.norm()
                        )
                results[kind] = variants
            else:
                model = create_model(
                    kind, len(ck["entities"]), len(ck["relations"])
                ).to(device)
                model.load_state_dict(ck["state_dict"])
                scores = score_candidates(
                    model,
                    {t: i for i, t in enumerate(ck["entities"])},
                    {r: i for i, r in enumerate(ck["relations"])},
                    test,
                    candidates,
                    device,
                )
                results[kind] = {
                    "original": score_summary(scores, truths, permutations, expected)
                }
            print(
                kind,
                [(k, v["mrr"], v["shuffled_mrr"]) for k, v in results[kind].items()],
                flush=True,
            )
    (RESULT_DIR / "checkpoint_diagnosis.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
