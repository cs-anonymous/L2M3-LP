"""Measure target-label transfer between MOFs from the same DOI."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from project_paths import GRAPH, GRAPH_DATA, PAPER_OVERLAP_SPLIT, RUNS, resolve_split_file
from train_compgcn_pytorch import TARGET_RELATIONS, read_csv, read_triples


def rank_metrics(train_mofs, test_mofs, doi_by_mof, triples):
    train_labels = defaultdict(lambda: defaultdict(set))
    test_labels = defaultdict(lambda: defaultdict(set))
    train_frequency = defaultdict(Counter)
    for head, relation, tail in triples:
        if relation not in TARGET_RELATIONS:
            continue
        if head in train_mofs:
            train_labels[relation][head].add(tail)
            train_frequency[relation][tail] += 1
        elif head in test_mofs:
            test_labels[relation][head].add(tail)

    train_by_doi = defaultdict(set)
    for mof in train_mofs:
        train_by_doi[doi_by_mof[mof]].add(mof)

    results = {}
    for relation in TARGET_RELATIONS:
        candidates = set(train_frequency[relation])
        ordered_frequency = sorted(
            candidates, key=lambda tail: (-train_frequency[relation][tail], tail)
        )
        covered_edges = []
        direct_transfer_edges = 0
        test_edges = 0
        mrr_frequency = []
        mrr_paper_then_frequency = []
        mrr_frequency_with_sibling = []
        mrr_paper_with_sibling = []
        sibling_heads = set()
        heads_with_transferable_label = set()

        for head in test_mofs:
            truths = test_labels[relation].get(head, set())
            if not truths:
                continue
            test_edges += len(truths)
            siblings = train_by_doi.get(doi_by_mof[head], set())
            if siblings:
                sibling_heads.add(head)
            sibling_label_counts = Counter(
                tail
                for sibling in siblings
                for tail in train_labels[relation].get(sibling, set())
            )
            direct = truths & candidates & set(sibling_label_counts)
            direct_transfer_edges += len(direct)
            if direct:
                heads_with_transferable_label.add(head)
            covered = truths & candidates
            if not covered:
                continue
            covered_edges.extend((head, tail) for tail in covered)

            paper_order = sorted(
                candidates,
                key=lambda tail: (
                    -sibling_label_counts[tail],
                    -train_frequency[relation][tail],
                    tail,
                ),
            )
            frequency_position = {tail: index for index, tail in enumerate(ordered_frequency)}
            paper_position = {tail: index for index, tail in enumerate(paper_order)}
            for tail in covered:
                other_truths = covered - {tail}
                frequency_rank = 1 + sum(
                    frequency_position[candidate] < frequency_position[tail]
                    for candidate in candidates - other_truths
                )
                paper_rank = 1 + sum(
                    paper_position[candidate] < paper_position[tail]
                    for candidate in candidates - other_truths
                )
                mrr_frequency.append(1 / frequency_rank)
                mrr_paper_then_frequency.append(1 / paper_rank)
                if siblings:
                    mrr_frequency_with_sibling.append(1 / frequency_rank)
                    mrr_paper_with_sibling.append(1 / paper_rank)

        results[relation] = {
            "test_edges": test_edges,
            "candidate_tails": len(candidates),
            "candidate_covered_edges": len(covered_edges),
            "candidate_coverage": len(covered_edges) / max(1, test_edges),
            "test_mofs_with_train_doi_sibling": len(sibling_heads),
            "test_mofs_with_sibling_label_match": len(heads_with_transferable_label),
            "same_doi_transferable_edges": direct_transfer_edges,
            "same_doi_transferable_edge_share": direct_transfer_edges / max(1, test_edges),
            "frequency_mrr": mean(mrr_frequency) if mrr_frequency else None,
            "paper_then_frequency_mrr": mean(mrr_paper_then_frequency)
            if mrr_paper_then_frequency else None,
            "frequency_mrr_on_sibling_heads": mean(mrr_frequency_with_sibling)
            if mrr_frequency_with_sibling else None,
            "paper_then_frequency_mrr_on_sibling_heads": mean(mrr_paper_with_sibling)
            if mrr_paper_with_sibling else None,
        }
    valid_frequency = [r["frequency_mrr"] for r in results.values() if r["frequency_mrr"] is not None]
    valid_paper = [r["paper_then_frequency_mrr"] for r in results.values()
                   if r["paper_then_frequency_mrr"] is not None]
    return {
        "macro_frequency_mrr": mean(valid_frequency),
        "macro_paper_then_frequency_mrr": mean(valid_paper),
        "relations": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-file", type=resolve_split_file,
                        default=PAPER_OVERLAP_SPLIT)
    args = parser.parse_args()

    split_rows = read_csv(args.split_file)
    graph_mofs = {
        row["id"] for row in read_csv(GRAPH / "nodes.csv")
        if row["type"] == "MOF"
    }
    records = {
        row["mof_id"]: row for row in read_csv(GRAPH_DATA / "csd_records.csv")
        if row["mof_id"] in graph_mofs
    }
    doi_by_mof = {mof: row["doi"].strip().lower() for mof, row in records.items()}
    test = {row["mof_id"] for row in split_rows if row["test_1160"]}
    triples = read_triples(GRAPH / "triples.tsv")
    output = {"split_file": args.split_file.name, "test_mofs": len(test), "sizes": {}}
    for size in (3000, 6000):
        train = {
            row["mof_id"] for row in split_rows if row[f"train_{size}"]
        }
        test_dois = {doi_by_mof[mof] for mof in test}
        train_dois = {doi_by_mof[mof] for mof in train}
        overlap = test_dois & train_dois
        test_with_sibling = sum(doi_by_mof[mof] in train_dois for mof in test)
        output["sizes"][str(size)] = {
            "train_mofs": len(train),
            "train_dois": len(train_dois),
            "test_dois": len(test_dois),
            "overlapping_dois": len(overlap),
            "test_mofs_with_train_doi_sibling": test_with_sibling,
            **rank_metrics(train, test, doi_by_mof, triples),
        }
    path = RUNS / "paper_overlap_transfer_seed2026.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
