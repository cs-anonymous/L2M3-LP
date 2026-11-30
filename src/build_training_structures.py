"""Recompute uniform periodic CIF structure inputs for the link-prediction ablation."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from build_publication import OUTPUT, csv_rows
from project_paths import DOI_GROUPED_SPLIT
from cif_structure import SOURCE, derive_structure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()
    records = csv_rows(OUTPUT / "csd_records.csv")
    tasks = [
        ("M0" + row["refcode"], (OUTPUT / row["cleaned_cif_file"]).resolve())
        for row in records
    ]
    if len(tasks) != 8790 or len({mof for mof, _ in tasks}) != len(tasks):
        raise ValueError("Expected one CIF task for each L2M3 Refcode")

    mofs = {
        row["mof_id"]
        for row in csv_rows(DOI_GROUPED_SPLIT)
    }
    targets = {
        mof for mof in mofs
    }
    if len(targets) != 7160:
        raise ValueError("The model requires the 7,160 selected MOFs")

    fused_mofs = targets
    tasks = [(mof, path) for mof, path in tasks if mof in fused_mofs]
    edges = set()
    definitions = {}
    neighbor_counts = Counter()
    out = OUTPUT / "graph_7160"
    edge_path = out / "structure_input_edges.tsv.tmp"
    node_path = out / "structure_input_nodes.csv.tmp"

    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for index, (mof, graph_edges, graph_nodes, _, pair_count) in enumerate(
            pool.map(derive_structure, tasks, chunksize=8), 1
        ):
            if not pair_count:
                raise ValueError(f"No periodic neighbors for {mof}")
            edges.update(tuple(edge) for edge in graph_edges)
            neighbor_counts[mof] = pair_count
            for node_id, definition in graph_nodes.items():
                previous = definitions.setdefault(node_id, definition)
                if previous != definition:
                    raise ValueError(f"Conflicting structure feature for {node_id}")
            if index % 500 == 0:
                print(f"Recomputed {index}/{len(tasks)} CIFs", flush=True)

    for mof in fused_mofs:
        if not any(head == mof and relation == "hasBond" for head, relation, _ in edges):
            raise ValueError(f"Missing hasBond for {mof}")
        if not any(head == mof and relation == "hasKernel" for head, relation, _ in edges):
            raise ValueError(f"Missing hasKernel for {mof}")

    if not edges:
        raise ValueError("No structure edges were generated")
    with edge_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerows(sorted(edges))
    with node_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=("id", "type", "structural_feature"), extrasaction="ignore"
        )
        writer.writeheader()
        rows = []
        for node_id, definition in sorted(definitions.items()):
            if node_id.startswith("B1"):
                node_type = "Bond"
                feature = {"elements_atomic_numbers": definition}
            elif node_id.startswith("K1"):
                node_type = "Kernel"
                atomic_number = 0 if node_id == "K100" else int(node_id[2:4])
                feature = {"level": 1, "atomic_number": atomic_number}
            elif node_id.startswith(("K2g", "K3g")):
                node_type = "Kernel"
                level = int(node_id[1])
                center, neighbors = definition
                feature = {"level": level, "center": center, "neighbors": neighbors}
            else:
                raise ValueError(f"Unknown structural entity ID {node_id}")
            rows.append({
                "id": node_id, "type": node_type,
                "structural_feature": json.dumps(feature, separators=(",", ":")),
            })
        writer.writerows(rows)

    edge_path.replace(out / "structure_input_edges.tsv")
    node_path.replace(out / "structure_input_nodes.csv")
    print({
        "mofs": len(fused_mofs), "edges": len(edges), "structure_nodes": len(definitions),
        "relations": dict(Counter(relation for _, relation, _ in edges)),
        "minimum_atomic_neighbors": min(neighbor_counts.values()),
        "mean_atomic_neighbors": round(sum(neighbor_counts.values()) / len(neighbor_counts), 2),
        "maximum_atomic_neighbors": max(neighbor_counts.values()),
        "source": SOURCE,
    }, flush=True)


if __name__ == "__main__":
    main()
