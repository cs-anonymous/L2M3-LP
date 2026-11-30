"""Compare MOF6000 embeddings on overall and three-hop solvent rankings."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from audit_link_prediction import score_checkpoint, summarize
from audit_structure_transfer import evaluate as evaluate_structure
from audit_structure_transfer import nearest_kernel_neighbors, read_kernel_sets
from project_paths import GRAPH, RUNS
from train_compgcn_pytorch import (
    MODES, TARGET_RELATIONS, read_csv, read_triples, select_synthesis_context,
)
from train_kge import MODELS, create_model, evaluation_labels, load_experiment, score_candidates


SOLVENT = "hasSolvent"


def score_kge_checkpoint(kind, tag, heads, candidates, device):
    name = f"{kind}_6000_{tag}_seed42.pt"
    saved = torch.load(RUNS / name, weights_only=False, map_location="cpu")
    entity_index = {node: index for index, node in enumerate(saved["entities"])}
    relation_index = {relation: index for index, relation in enumerate(saved["relations"])}
    model = create_model(kind, len(entity_index), len(relation_index)).to(device)
    model.load_state_dict(saved["state_dict"])
    return score_candidates(model, entity_index, relation_index, heads, candidates, device)


def solvent_rule_scores(heads, neighbors, train_labels, tails, frequencies):
    """Use the established top-50 similarity-weighted vote and frequency tie-break."""
    tail_index = {tail: column for column, tail in enumerate(tails)}
    votes = np.zeros((len(heads), len(tails)))
    ordered = np.empty(votes.shape, dtype=np.float64)
    frequency = np.array([frequencies[tail] for tail in tails])
    for row, head in enumerate(heads):
        for neighbor, weight in neighbors[head]:
            for tail in train_labels.get(neighbor, ()):
                votes[row, tail_index[tail]] += weight
        order = np.lexsort((np.arange(len(tails)), -frequency, -votes[row]))
        ordered[row, order] = -np.arange(len(tails))
    return ordered, votes


def diagnose_solvent(heads, labels, tails, scores, votes, without_train_doi):
    columns = {tail: column for column, tail in enumerate(tails)}
    tail_order = np.arange(len(tails))
    model_names = tuple(scores)
    groups = {name: [] for name in (
        "all_test", "with_path_support", "rule_recovers_frequency_miss",
        "without_train_doi", "without_train_doi_with_path_support",
        "without_train_doi_rule_recovers_frequency_miss",
    )}

    for row, head in enumerate(heads):
        truth = [columns[tail] for tail in labels[head] if tail in columns]
        allowed = np.ones(len(tails), dtype=bool)
        allowed[truth] = False
        for target in truth:
            ranks = {}
            for model, matrix in scores.items():
                values = matrix[row]
                ahead = (values > values[target]) | (
                    (values == values[target]) & (tail_order < target)
                )
                ranks[model] = 1 + np.count_nonzero(allowed & ahead)
            groups["all_test"].append(ranks)
            supported = votes[row, target] > 0
            recovered = ranks["frequency"] > 1 and ranks["kernel_rule"] == 1
            if supported:
                groups["with_path_support"].append(ranks)
            if recovered:
                groups["rule_recovers_frequency_miss"].append(ranks)
            if head in without_train_doi:
                groups["without_train_doi"].append(ranks)
                if supported:
                    groups["without_train_doi_with_path_support"].append(ranks)
                if recovered:
                    groups["without_train_doi_rule_recovers_frequency_miss"].append(ranks)

    result = {}
    for name, ranks in groups.items():
        result[name] = {
            "solvent_edges": len(ranks),
            "models": {
                model: {
                    "mrr": float(np.mean([1 / row[model] for row in ranks])),
                    "hits_at_1_count": int(sum(row[model] == 1 for row in ranks)),
                }
                for model in model_names
            } if ranks else {},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    _, triples, _, _, train, test = load_experiment(args.split_file)
    splits = read_csv(args.split_file)
    dois = {row["mof_id"]: row["doi"].strip().lower() for row in splits}
    train_dois = {dois[head] for head in train}
    without_train_doi = {head for head in test if dois[head] not in train_dois}
    heads = sorted(test)
    structures = read_triples(GRAPH / "structure_input_edges.tsv")
    publication = [edge for edge in triples if edge[1] in MODES["P"]]
    nodes = {row["id"]: row for row in read_csv(GRAPH / "nodes.csv")}
    nodes.update({row["id"]: row for row in read_csv(GRAPH / "structure_input_nodes.csv")})
    synthesis = select_synthesis_context(triples, train)
    frequencies = {
        relation: Counter(tail for _, r, tail in synthesis if r == relation)
        for relation in TARGET_RELATIONS
    }
    candidates = {relation: sorted(frequencies[relation]) for relation in TARGET_RELATIONS}
    scores = {
        "frequency": {
            relation: np.broadcast_to(
                [frequencies[relation][tail] for tail in tails], (len(heads), len(tails)),
            )
            for relation, tails in candidates.items()
        },
        "compgcn": score_checkpoint(
            "SP", 6000, f"{args.run_tag}_synthesis_context", train, heads, splits,
            publication, structures, nodes, synthesis, candidates, device,
        ),
    }
    torch.set_float32_matmul_precision("high")
    for model in MODELS:
        scores[model] = score_kge_checkpoint(model, args.run_tag, heads, candidates, device)
    labels = evaluation_labels(triples, test)
    neighbors = nearest_kernel_neighbors(train, test, read_kernel_sets(train | test))
    rule_scores, votes = solvent_rule_scores(
        heads, neighbors, evaluation_labels(triples, train)[SOLVENT],
        candidates[SOLVENT], frequencies[SOLVENT],
    )
    overview = {
        model: summarize(matrix, candidates, heads, labels)
        for model, matrix in scores.items()
    }
    structure = evaluate_structure(train, test, triples, neighbors)
    overview["kernel_rule"] = {
        "macro_mrr": structure["macro_top_50_kernel_neighbor_mrr"],
        "relations": {
            relation: {
                "mrr": metrics["top_50_kernel_neighbor_mrr"],
                "edges": metrics["candidate_covered_edges"],
                "positive_edges": metrics["test_positive_edges"],
                "coverage": metrics["candidate_coverage"],
            }
            for relation, metrics in structure["relations"].items()
        },
    }
    solvent_scores = {model: matrix[SOLVENT] for model, matrix in scores.items()}
    solvent_scores["kernel_rule"] = rule_scores
    diagnosis = diagnose_solvent(
        heads, labels[SOLVENT], candidates[SOLVENT], solvent_scores, votes, without_train_doi,
    )
    result = {
        "test_mofs": len(test), "test_mofs_without_train_doi": len(without_train_doi),
        "overview": overview, "solvent_three_hop": diagnosis,
    }
    output = RUNS / f"kge_comparison_{args.run_tag}_seed42.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "test_macro_mrr": {model: row["macro_mrr"] for model, row in overview.items()},
        "solvent": diagnosis["all_test"],
        "rule_recovers_frequency_miss": diagnosis["rule_recovers_frequency_miss"],
    }, indent=2))


if __name__ == "__main__":
    main()
