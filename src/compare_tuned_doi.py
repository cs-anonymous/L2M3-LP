"""Paired DOI bootstrap of filtered link prediction Hits@1 before and after tuning."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_filtered_doi import (
    FILTERED_GRAPH, GRAPH_TENSORS, RESULT_DIR, load_split,
)
from rgcn import RGCN
from train_compgcn_pytorch import (
    MODES, TARGET_RELATIONS, CompGCN, build_graph, read_csv, read_triples, select_synthesis_context,
)
from train_kge import ComplEx, ConvE, evaluation_labels, score_candidates


@torch.inference_mode()
def load_scores(directory, kind, heads, graph, candidates, device):
    checkpoint = torch.load(directory / f"{kind}.pt", map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if kind in {"conve", "complex"}:
        sizes = len(checkpoint["entities"]), len(checkpoint["relations"])
        model = ConvE(*sizes) if kind == "conve" else ComplEx(*sizes, width=config.get("width", 128))
        model = model.to(device)
        model.load_state_dict(checkpoint["state_dict"])
        return score_candidates(
            model, {t: i for i, t in enumerate(checkpoint["entities"])},
            {r: i for i, r in enumerate(checkpoint["relations"])}, heads, candidates, device,
        )
    options = dict(node_count=len(graph["node_map"]), type_count=graph["type_count"],
                   relation_count=graph["relation_count"], identity_mask=graph["identity_mask"],
                   width=config.get("width", 128), layer_count=config.get("layers", 3))
    assert checkpoint["entities"] == list(graph["node_map"])
    model = RGCN(**options) if kind == "rgcn" else CompGCN(**options, forward_count=graph["forward_count"])
    model = model.to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    queries = torch.tensor([graph["node_map"][h] for h in heads], device=device)
    encoded = model.encode(*(graph[k] for k in GRAPH_TENSORS), graph["forward_count"])[queries]
    index = {t: i for i, t in enumerate(checkpoint["tail_entities"])}
    return {
        rel: model.score_all(encoded, i, torch.tensor([index[t] for t in candidates[rel]], device=device)).cpu().numpy()
        for i, rel in enumerate(TARGET_RELATIONS)
    }


def hits_by_paper(scores, candidates, heads, labels, paper_index):
    counts = np.zeros((int(paper_index.max()) + 1, len(TARGET_RELATIONS)), dtype=int)
    hits = np.zeros_like(counts)
    for i, relation in enumerate(TARGET_RELATIONS):
        index = {tail: col for col, tail in enumerate(candidates[relation])}
        # Stable order on ID-sorted candidates implements the benchmark's tie policy.
        ordered = np.argsort(-scores[relation], axis=1, kind="stable")
        for row, head in enumerate(heads):
            truth = {index[tail] for tail in labels[relation][head] if tail in index}
            paper = paper_index[row]
            counts[paper, i] += len(truth)
            for col in ordered[row]:
                if col not in truth:
                    break
                hits[paper, i] += 1
    return counts, hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=RESULT_DIR / "tuned")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rows, _, _, train, test = load_split()
    triples = read_triples(FILTERED_GRAPH / "triples.tsv")
    train_edges = select_synthesis_context(triples, train)
    nodes = {row["id"]: row for row in read_csv(FILTERED_GRAPH / "nodes.csv")}
    graph = build_graph("SP", rows, train | test, [e for e in triples if e[1] in MODES["P"]],
                        [e for e in triples if e[1] in MODES["S"]], nodes, train_edges)
    for key in GRAPH_TENSORS:
        graph[key] = graph[key].to(device)
    heads = sorted(test)
    labels = evaluation_labels(triples, test)
    candidates = {r: sorted({t for _, rel, t in train_edges if rel == r}) for r in TARGET_RELATIONS}
    expected_coverage = sum(
        len(set(tails).intersection(candidates[relation]))
        for relation, by_head in labels.items() for tails in by_head.values()
    )
    doi_by_head = {row["mof_id"]: row["doi"].strip().lower() for row in rows}
    papers, paper_index = np.unique([doi_by_head[h] for h in heads], return_inverse=True)
    assert len(papers) == 407
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(papers), np.full(len(papers), 1 / len(papers)), size=2000)
    comparison = []
    for kind in ("rgcn", "compgcn", "conve", "complex"):
        hit_tables = []
        results = []
        for directory in (RESULT_DIR, args.output):
            scores = load_scores(directory, kind, heads, graph, candidates, device)
            result = json.loads((directory / f"{kind}.json").read_text())
            counts, hits = hits_by_paper(scores, candidates, heads, labels, paper_index)
            assert counts.sum() == expected_coverage
            np.testing.assert_allclose(hits.sum(axis=0) / counts.sum(axis=0),
                                       [result["relations"][r]["hits_at_1"] for r in TARGET_RELATIONS])
            hit_tables.append(hits)
            results.append(result)
        delta = hit_tables[1] - hit_tables[0]
        differences = ((weights @ delta) / (weights @ counts)).mean(axis=1)
        lower, upper = np.quantile(differences, [.025, .975])
        before, after = results
        comparison.append(dict(
            model=kind, baseline_hits1=before["macro"]["hits_at_1"], tuned_hits1=after["macro"]["hits_at_1"],
            delta_hits1=(delta.sum(axis=0) / counts.sum(axis=0)).mean(),
            delta_ci_low=lower, delta_ci_high=upper,
            baseline_mrr=before["macro"]["mrr"], tuned_mrr=after["macro"]["mrr"],
            all_test_hits1=after["all_test_hits_at_1"], validation_hits1=after["validation"]["hits_at_1"],
            epochs=after["validation"]["epoch"], trial=after["winner_trial"],
        ))
    with (args.output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)


if __name__ == "__main__":
    main()
