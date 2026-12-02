"""Create deterministic nested MOF train-size splits and relation coverage stats."""

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from project_paths import DOI_GROUPED_SPLIT, GRAPH, GRAPH_DATA, SPLITS
TARGET_RELATIONS = (
    "hasMetal", "hasLinker", "hasSolvent", "hasMethod",
    "hasOperation", "hasOtherPrecursor", "hasTemperatureRange", "hasTimeRange", "hasSolution",
)
STRUCTURE_RELATIONS = {"hasBond", "hasKernel", "subKernel"}
PUBLICATION_RELATIONS = {"hasPaper", "hasAuthor", "hasJournal", "hasColor", "hasHabit"}
SEED = 42


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def choose_doi_groups(order, groups, target):
    selected = set()
    for doi in order:
        size = len(groups[doi])
        if size <= target:
            selected.add(doi)
            target -= size
        if target == 0:
            return selected
    raise ValueError(f"Could not make an exact group split. Remaining size {target}")


def main():
    graph_rows = read_csv(GRAPH / "nodes.csv")
    mof_ids = {row["id"] for row in graph_rows if row["type"] == "MOF"}
    records = [row for row in read_csv(GRAPH_DATA / "csd_records.csv") if row["mof_id"] in mof_ids]
    if len(records) != 7160 or len({row["mof_id"] for row in records}) != 7160:
        raise ValueError("The 7,160-MOF graph and CSD record table do not match")

    groups = defaultdict(set)
    for row in records:
        groups[row["doi"]].add(row["mof_id"])
    order = sorted(groups)
    random.Random(SEED).shuffle(order)
    test_dois = choose_doi_groups(order, groups, 1160)
    train_dois = set(groups) - test_dois
    train3000_dois = choose_doi_groups(
        [doi for doi in order if doi not in test_dois], groups, 3000
    )
    validation_order = [
        doi for doi in order
        if doi not in test_dois and doi not in train3000_dois
    ]
    random.Random(SEED + 1).shuffle(validation_order)
    validation_dois = choose_doi_groups(validation_order, groups, 600)
    test = set().union(*(groups[doi] for doi in test_dois))
    train6000 = set().union(*(groups[doi] for doi in train_dois))
    train3000 = set().union(*(groups[doi] for doi in train3000_dois))
    validation = set().union(*(groups[doi] for doi in validation_dois))
    train6000_fit = train6000 - validation
    if (len(test), len(train6000), len(train3000), len(validation)) != (1160, 6000, 3000, 600):
        raise ValueError("Unexpected split sizes")
    if (
        test & train6000 or test & train3000 or train3000 - train6000
        or validation & train3000 or validation & test or train3000 - train6000_fit
    ):
        raise ValueError("Nested split invariant failed")

    split_rows = []
    for row in sorted(records, key=lambda item: item["mof_id"]):
        mof = row["mof_id"]
        split_rows.append({
            "mof_id": mof,
            "refcode": row["refcode"],
            "doi": row["doi"],
            "test_1160": "test" if mof in test else "",
            "train_6000": "train" if mof in train6000 else "",
            "train_3000": "train" if mof in train3000 else "",
            "validation_600": "validation" if mof in validation else "",
            "train_6000_fit": "train" if mof in train6000_fit else "",
            "test_doi_group": "test" if row["doi"] in test_dois else "",
            "train_3000_doi_group": "train" if row["doi"] in train3000_dois else "",
        })
    with (DOI_GROUPED_SPLIT).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(split_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(split_rows)

    triples = []
    with (GRAPH / "triples.tsv").open(encoding="utf-8") as file:
        triples = [tuple(row) for row in csv.reader(file, delimiter="\t")]
    by_head_relation = defaultdict(list)
    for head, relation, tail in triples:
        if relation in TARGET_RELATIONS:
            by_head_relation[relation].append((head, tail))
    split_sets = {
        "test_1160": test,
        "train_6000": train6000,
        "train_3000": train3000,
        "validation_600": validation,
        "train_6000_fit": train6000_fit,
    }
    stats = []
    train_tails = {
        split: {
            relation: {tail for head, tail in by_head_relation[relation] if head in mof_set}
            for relation in TARGET_RELATIONS
        }
        for split, mof_set in split_sets.items()
    }
    for split, mof_set in split_sets.items():
        for relation in TARGET_RELATIONS:
            edges = [(head, tail) for head, tail in by_head_relation[relation] if head in mof_set]
            stats.append({
                "split": split,
                "relation": relation,
                "mof_count": len(mof_set),
                "head_count": len({head for head, _ in edges}),
                "edge_count": len(edges),
                "unique_tail_count": len({tail for _, tail in edges}),
                "unseen_tail_count_vs_train6000": "",
                "unseen_tail_count_vs_train3000": "",
            })
    for relation in TARGET_RELATIONS:
        test_edges = by_head_relation[relation]
        test_edges = [(head, tail) for head, tail in test_edges if head in test]
        row = next(item for item in stats if item["split"] == "test_1160" and item["relation"] == relation)
        row["unseen_tail_count_vs_train6000"] = sum(
            tail not in train_tails["train_6000"][relation] for _, tail in test_edges
        )
        row["unseen_tail_count_vs_train3000"] = sum(
            tail not in train_tails["train_3000"][relation] for _, tail in test_edges
        )
    with (SPLITS / "ablation_relation_stats.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(stats[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)

    region_counts = Counter()
    for head, relation, tail in triples:
        for split, mof_set in split_sets.items():
            if head in mof_set:
                if relation in STRUCTURE_RELATIONS:
                    region_counts[split, "structure_edges"] += 1
                if relation in PUBLICATION_RELATIONS:
                    region_counts[split, "publication_edges"] += 1
    print({
        "test_mofs": len(test), "train6000_mofs": len(train6000),
        "train3000_mofs": len(train3000), "test_dois": len(test_dois),
        "validation_mofs": len(validation), "validation_dois": len(validation_dois),
        "train6000_fit_mofs": len(train6000_fit),
        "train6000_dois": len(train_dois), "train3000_dois": len(train3000_dois),
        "region_head_edge_counts": dict(region_counts),
    })


if __name__ == "__main__":
    main()
