"""Compare saved models, frequency ranking, and random ranking on fixed candidates."""

import json
import argparse
from collections import Counter, defaultdict
from statistics import mean

import numpy as np
import torch

from project_paths import GRAPH, RUNS, resolve_split_file
from train_compgcn_pytorch import (
    SPLIT_FILE, MODES, TARGET_RELATIONS, CompGCN, build_graph,
    read_csv, read_triples, select_synthesis_context, selected_mofs,
)


def score_checkpoint(mode, size, tag, mofs, test, splits, publication, structure, nodes,
                     synthesis_context, candidates, device):
    run_tag = f"_{tag}" if tag else ""
    checkpoint = torch.load(
        RUNS / f"{mode}_{size}{run_tag}_final_seed42.pt",
        map_location="cpu", weights_only=False,
    )
    saved_context = (
        synthesis_context if checkpoint.get("config", {}).get("synthesis_context") else ()
    )
    graph = build_graph(
        mode, splits, mofs.union(test), publication, structure, nodes, saved_context,
    )
    assert list(graph["node_map"]) == checkpoint["node_ids"]
    model = CompGCN(
        len(graph["node_map"]), graph["type_count"], graph["relation_count"],
        graph["forward_count"], graph["identity_mask"],
        layer_count=checkpoint.get("layers", 2),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    tail_ids = {tail: index for index, tail in enumerate(checkpoint["tail_entities"])}
    test_ids = torch.tensor([graph["node_map"][head] for head in test], device=device)
    with torch.inference_mode():
        encoded = model.encode(
            *(graph[key].to(device) for key in (
                "node_type_ids", "src", "dst", "edge_relation", "edge_norm",
            )),
            graph["forward_count"],
        )[test_ids]
        return {
            relation: model.score_all(
                encoded, index, torch.tensor([tail_ids[t] for t in candidates[relation]], device=device),
            ).cpu().numpy()
            for index, relation in enumerate(TARGET_RELATIONS)
        }


def summarize(scores, candidates, test, labels):
    results = {}
    for relation in TARGET_RELATIONS:
        tails = candidates[relation]
        columns = {tail: index for index, tail in enumerate(tails)}
        ranks, chance = [], []
        top1 = Counter(scores[relation].argmax(axis=1).tolist())
        for row, head in enumerate(test):
            truth = [columns[tail] for tail in labels[relation][head] if tail in columns]
            if not truth:
                continue
            values = scores[relation][row]
            available = np.ones(len(tails), dtype=bool)
            available[truth] = False
            remaining = int(available.sum()) + 1
            expected_random_rr = mean(1 / rank for rank in range(1, remaining + 1))
            for target in truth:
                # Candidates are ordered by ID for deterministic tie breaking.
                better = (values > values[target]) | (
                    (values == values[target]) & (np.arange(len(tails)) < target)
                )
                ranks.append(1 + np.count_nonzero(available & better))
                chance.append(expected_random_rr)
        results[relation] = {
            "mrr": mean(1 / rank for rank in ranks),
            **{f"hits_at_{k}": sum(int(rank <= k) for rank in ranks) / len(ranks) for k in (1, 3, 10)},
            "random_mrr": mean(chance),
            "edges": len(ranks),
            "candidates": len(tails),
            "distinct_top1": len(top1),
            "dominant_top1_share": top1.most_common(1)[0][1] / len(test),
        }
    return {
        "macro_mrr": mean(r["mrr"] for r in results.values()),
        "random_macro_mrr": mean(r["random_mrr"] for r in results.values()),
        "relations": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-file", type=resolve_split_file,
                        default=SPLIT_FILE)
    parser.add_argument("--run-tag", default="paper_overlap")
    args = parser.parse_args()
    splits = read_csv(args.split_file)
    test = sorted(selected_mofs(splits, "test_1160"))
    train = {size: selected_mofs(splits, f"train_{size}") for size in (3000, 6000)}
    assert train[3000] <= train[6000]
    triples = read_triples(GRAPH / "triples.tsv")
    publication = [edge for edge in triples if edge[1] in MODES["P"]]
    structure = read_triples(GRAPH / "structure_input_edges.tsv")
    nodes = {row["id"]: row for row in read_csv(GRAPH / "nodes.csv")}
    nodes.update({row["id"]: row for row in read_csv(GRAPH / "structure_input_nodes.csv")})
    frequencies = {size: defaultdict(Counter) for size in train}
    labels = defaultdict(lambda: defaultdict(set))
    test_set = set(test)
    for head, relation, tail in triples:
        if relation not in TARGET_RELATIONS:
            continue
        if head in test_set:
            labels[relation][head].add(tail)
        for size, mofs in train.items():
            if head in mofs:
                frequencies[size][relation][tail] += 1

    def candidates_for(size):
        return {relation: sorted(frequencies[size][relation]) for relation in TARGET_RELATIONS}

    common = candidates_for(3000)
    result = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for size, mofs in train.items():
        native = candidates_for(size)
        synthesis_context = select_synthesis_context(triples, mofs)
        subsets = {"native": native, "common": common}
        indices = {
            relation: {tail: position for position, tail in enumerate(tails)}
            for relation, tails in native.items()
        }
        frequency_scores = {
            relation: np.broadcast_to(
                [frequencies[size][relation][tail] for tail in tails], (len(test), len(tails)),
            )
            for relation, tails in native.items()
        }
        variants = {"frequency": frequency_scores}
        for mode in ("N", "S", "P", "SP"):
            variants[mode] = score_checkpoint(
                mode, size, args.run_tag, mofs, test, splits, publication, structure,
                nodes, synthesis_context, native, device,
            )
        result[size] = {
            pool: {
                mode: summarize({
                    relation: scores[relation][:, [indices[relation][tail] for tail in tails]]
                    for relation, tails in candidates.items()
                }, candidates, test, labels)
                for mode, scores in variants.items()
            }
            for pool, candidates in subsets.items()
        }
    audit_tag = f"_{args.run_tag}" if args.run_tag else ""
    path = RUNS / f"link_prediction_audit{audit_tag}_seed42.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for size, pools in result.items():
        for pool, models in pools.items():
            print(size, pool, {name: round(row["macro_mrr"], 6) for name, row in models.items()},
                  "random", round(models["frequency"]["random_macro_mrr"], 6))


if __name__ == "__main__":
    main()
