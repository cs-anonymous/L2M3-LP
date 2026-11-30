"""Test label transfer from the 50 most similar training MOFs by kernel overlap."""

import json
import math
from collections import Counter, defaultdict
from statistics import mean

import numpy as np
from scipy.sparse import csr_matrix

from project_paths import GRAPH, GRAPH_DATA, PAPER_OVERLAP_SPLIT, RUNS
from train_compgcn_pytorch import TARGET_RELATIONS, read_csv, read_triples


TOP_K = 50


def read_kernel_sets(allowed_mofs):
    result = defaultdict(set)
    for head, relation, tail in read_triples(GRAPH / "structure_input_edges.tsv"):
        if relation == "hasKernel" and head in allowed_mofs and tail.startswith("K"):
            result[head].add(tail)
    return result


def nearest_kernel_neighbors(train, test, kernel_sets):
    mof_ids = sorted(train | test)
    kernel_ids = sorted({
        kernel for mof in mof_ids for kernel in kernel_sets.get(mof, set())
    })
    kernel_index = {kernel: index for index, kernel in enumerate(kernel_ids)}
    kernel_df = Counter(
        kernel for mof in mof_ids for kernel in kernel_sets.get(mof, set())
    )
    inverse_document_frequency = {
        kernel: 1.0 + math.log((1 + len(mof_ids)) / (1 + count))
        for kernel, count in kernel_df.items()
    }

    row_indices, column_indices, values = [], [], []
    for row_index, mof in enumerate(mof_ids):
        for kernel in kernel_sets.get(mof, set()):
            row_indices.append(row_index)
            column_indices.append(kernel_index[kernel])
            values.append(math.sqrt(inverse_document_frequency[kernel]))
    features = csr_matrix(
        (values, (row_indices, column_indices)),
        shape=(len(mof_ids), len(kernel_ids)),
    )
    row_by_mof = {mof: index for index, mof in enumerate(mof_ids)}
    train_ids = sorted(train)
    test_ids = sorted(test)
    train_rows = np.asarray([row_by_mof[mof] for mof in train_ids])
    test_rows = np.asarray([row_by_mof[mof] for mof in test_ids])

    weighted_intersections = (features[test_rows] @ features[train_rows].T).toarray()
    feature_weights = np.asarray(features.power(2).sum(axis=1)).ravel()
    union_weights = (
        feature_weights[test_rows, None]
        + feature_weights[train_rows][None, :]
        - weighted_intersections
    )
    similarities = np.divide(
        weighted_intersections,
        union_weights,
        out=np.zeros_like(weighted_intersections),
        where=union_weights > 0,
    )

    neighbors_by_test = {}
    for row_index, head in enumerate(test_ids):
        row = similarities[row_index]
        nonzero = np.flatnonzero(row > 0)
        ordered = sorted(
            nonzero,
            key=lambda index: (-row[index], train_ids[index]),
        )[:TOP_K]
        neighbors_by_test[head] = [
            (train_ids[index], float(row[index])) for index in ordered
        ]
    return neighbors_by_test


def evaluate(train, test, triples, neighbors_by_test):
    train_labels = defaultdict(lambda: defaultdict(set))
    test_labels = defaultdict(lambda: defaultdict(set))
    train_frequency = defaultdict(Counter)
    for head, relation, tail in triples:
        if relation not in TARGET_RELATIONS:
            continue
        if head in train:
            train_labels[relation][head].add(tail)
            train_frequency[relation][tail] += 1
        elif head in test:
            test_labels[relation][head].add(tail)

    relation_results = {}
    for relation in TARGET_RELATIONS:
        candidates = set(train_frequency[relation])
        frequency_order = sorted(
            candidates, key=lambda tail: (-train_frequency[relation][tail], tail)
        )
        frequency_position = {tail: index for index, tail in enumerate(frequency_order)}
        frequency_rr, kernel_rr = [], []
        positive_edges, covered_edges, transferred_edges = 0, 0, 0
        heads_with_kernel_neighbors = 0

        for head in sorted(test):
            truths = test_labels[relation].get(head, set())
            if not truths:
                continue
            positive_edges += len(truths)
            covered = truths & candidates
            if not covered:
                continue
            covered_edges += len(covered)
            neighbors = neighbors_by_test[head]
            if neighbors:
                heads_with_kernel_neighbors += 1
            vote = Counter()
            for neighbor, similarity in neighbors:
                for tail in train_labels[relation].get(neighbor, set()):
                    vote[tail] += similarity
            transferred_edges += len(covered & set(vote))
            kernel_order = sorted(
                candidates,
                key=lambda tail: (
                    -vote[tail], -train_frequency[relation][tail], tail
                ),
            )
            kernel_position = {tail: index for index, tail in enumerate(kernel_order)}
            other_truths = covered
            for tail in covered:
                remaining = candidates - (other_truths - {tail})
                frequency_rank = 1 + sum(
                    frequency_position[other] < frequency_position[tail]
                    for other in remaining
                )
                kernel_rank = 1 + sum(
                    kernel_position[other] < kernel_position[tail]
                    for other in remaining
                )
                frequency_rr.append(1 / frequency_rank)
                kernel_rr.append(1 / kernel_rank)

        positive_heads = sum(bool(test_labels[relation].get(head)) for head in test)
        relation_results[relation] = {
            "train_candidate_tails": len(candidates),
            "test_positive_edges": positive_edges,
            "candidate_covered_edges": covered_edges,
            "candidate_coverage": covered_edges / max(1, positive_edges),
            "test_heads_with_shared_kernel_in_top_50": heads_with_kernel_neighbors,
            "test_heads_with_shared_kernel_share": heads_with_kernel_neighbors
            / max(1, positive_heads),
            "test_edges_with_same_tail_in_top_50_neighbors": transferred_edges,
            "top_50_neighbor_label_share": transferred_edges / max(1, positive_edges),
            "frequency_mrr": mean(frequency_rr) if frequency_rr else None,
            "top_50_kernel_neighbor_mrr": mean(kernel_rr) if kernel_rr else None,
        }

    frequency_values = [row["frequency_mrr"] for row in relation_results.values()
                        if row["frequency_mrr"] is not None]
    kernel_values = [row["top_50_kernel_neighbor_mrr"] for row in relation_results.values()
                     if row["top_50_kernel_neighbor_mrr"] is not None]
    return {
        "macro_frequency_mrr": mean(frequency_values),
        "macro_top_50_kernel_neighbor_mrr": mean(kernel_values),
        "relations": relation_results,
    }


def main():
    split_rows = read_csv(PAPER_OVERLAP_SPLIT)
    test = {row["mof_id"] for row in split_rows if row["test_1160"]}
    triples = read_triples(GRAPH / "triples.tsv")
    graph_mofs = {
        row["id"] for row in read_csv(GRAPH / "nodes.csv")
        if row["type"] == "MOF"
    }
    records = {
        row["mof_id"]: row for row in read_csv(GRAPH_DATA / "csd_records.csv")
        if row["mof_id"] in graph_mofs
    }
    doi_by_mof = {mof: row["doi"].strip().lower() for mof, row in records.items()}
    results = {"test_mofs": len(test), "top_k": TOP_K, "sizes": {}}
    for size in (3000, 6000):
        train = {row["mof_id"] for row in split_rows if row[f"train_{size}"]}
        kernel_sets = read_kernel_sets(train | test)
        neighbors = nearest_kernel_neighbors(train, test, kernel_sets)
        train_dois = {doi_by_mof[mof] for mof in train}
        test_with_sibling = {
            mof for mof in test if doi_by_mof[mof] in train_dois
        }
        results["sizes"][str(size)] = {
            "train_mofs": len(train),
            "mofs_with_kernel_features": len(kernel_sets),
            "all_test": evaluate(train, test, triples, neighbors),
            "test_with_train_doi_sibling": evaluate(
                train, test_with_sibling, triples, neighbors
            ),
            "test_without_train_doi_sibling": evaluate(
                train, test - test_with_sibling, triples, neighbors
            ),
        }
    output = RUNS / "structure_transfer_seed2026.json"
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
