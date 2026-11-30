"""Build the selected L2M3 and MOFKG-LP graph from local source files."""

import argparse
import csv
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from build_publication import L2M3, MOF_GRAPH, OUTPUT, csv_rows, hashed, json_lines, json_text
from cif_structure import SOURCE, derive_structure


MATERIAL_RELATIONS = {
    "metal_precursors": "hasMetal",
    "organic_ligands": "hasLinker",
    "other_precursors": "hasOtherPrecursor",
}
OPERATIONS = {
    "cooling": "cooling",
    "pH_adjustment": "pH adjustment",
    "washing": "washing",
    "filtration": "filtration",
    "drying": "drying",
}
CONDITION_RANGES = {
    "temperature": ("hasTemperatureRange", "TemperatureRange", "T0", "°C", (40, 100, 130, 160, 180)),
    "time": ("hasTimeRange", "TimeRange", "D0", "day", (0.25, 1, 2, 3, 4, 7)),
}
REACTION_STEPS = {
    "branched tube method", "hydrothermal treatment", "hydro(solvo)thermal reaction",
    "hydrothermal reaction", "metathetic reaction", "gel preparation", "dissolving",
}
WATER_KEY = "XLYOFNOQVPJJNP-UHFFFAOYSA-N"
NODE_TYPES = {"B": "Bond", "K": "Kernel"}


def normalize(value):
    return " ".join(str(value or "").lower().replace("_", " ").split())


def selected_rows():
    for row in csv_rows(L2M3 / "ACS_CSD_8790_standardized.csv"):
        lists = {key: json.loads(row[key]) for key in (*MATERIAL_RELATIONS, "solvent", "solution")}
        if lists["metal_precursors"] and (lists["solvent"] or lists["solution"]):
            yield "M0" + row["refcode"], row, lists


def legacy_structure(mofs, precursors):
    edges = set()
    kernel_children = defaultdict(set)
    bond_kernels = defaultdict(set)
    roots = mofs | precursors
    for filename in ("train.txt", "valid.txt", "test.txt"):
        with (MOF_GRAPH / filename).open(encoding="utf-8") as file:
            for line in file:
                head, relation, tail = line.rstrip("\r\n").split("\t")
                if relation == "subKernel":
                    kernel_children[head].add(tail)
                elif relation == "hasKernel" and head.startswith("B0"):
                    bond_kernels[head].add(tail)
                elif head in roots and relation in {"hasBond", "hasKernel"}:
                    edges.add((head, relation, tail))

    for bond in {tail for _, rel, tail in edges if rel == "hasBond"}:
        edges.update((bond, "hasKernel", kernel) for kernel in bond_kernels[bond])
    reached = {tail for _, rel, tail in edges if rel == "hasKernel"}
    pending = list(reached)
    while pending:
        head = pending.pop()
        for tail in kernel_children[head]:
            edges.add((head, "subKernel", tail))
            if tail not in reached:
                pending.append(tail)
                reached.add(tail)
    return edges


def reaction_solvents(row, lists, steps):
    """Use only the source field and step index from the component audit."""
    recipe_method = normalize(row["synthesis_method"])
    names = set()
    for provenance in json.loads(row["amount"]):
        if provenance["source_field"] not in {"solvent", "solution"}:
            continue
        index = provenance["process"]
        if not isinstance(index, int) or not 1 <= index <= len(steps):
            continue
        method = normalize(steps[index - 1].get("synthesis method"))
        if method and (method == recipe_method or method.endswith(" synthesis") or method in REACTION_STEPS):
            for item in provenance["items"]:
                field = item["field"]
                if field in {"solvent", "solution"}:
                    name = lists[field][item["index"] - 1]
                    if normalize(name) != "aqueous solution":
                        names.add(name)
    return names


def synthesis_edges(selected, nodes):
    recipes = {
        item["material"]["refcode"]: item["data"]
        for item in json_lines(L2M3 / "ACS_CSD_8790.jsonl")
    }
    audit = {row["refcode"]: row for row in csv_rows(L2M3 / "ACS_CSD_8790_standardization_audit.csv")}
    identifiers = defaultdict(set)
    for row in csv_rows(L2M3 / "ACS_CSD_8790_synonym_mapping.csv"):
        if row["chemical_identifier"]:
            identifiers[row["canonical_name"]].add(row["chemical_identifier"])
    edges = set()
    for mof, row, lists in selected:
        refcode = row["refcode"]
        raw = recipes[refcode]
        properties = json.loads(nodes[mof]["properties"])
        properties["cif_file"] = "../../" + row["cif_file"]
        properties["chemical_formula"] = row["chemical_formula"]
        for field in CONDITION_RANGES:
            properties[field] = float(row[field]) if row[field] else None
        for field in ("solvent", "solution"):
            properties[field] = lists[field]
        nodes[mof]["properties"] = json_text(properties)
        materials = {relation: set(lists[field]) for field, relation in MATERIAL_RELATIONS.items()}
        materials["hasSolvent"] = reaction_solvents(row, lists, raw.get("processes", []))
        for relation, names in materials.items():
            for name in sorted(names):
                keys = sorted(identifiers[name])
                if keys == [WATER_KEY]:
                    identifier = "P1962"
                    attributes = {"pubchem_cid": 962, "chemical_identifier": WATER_KEY}
                else:
                    key = keys[0] if len(keys) == 1 else name
                    identifier = hashed("P2", key)
                    attributes = {"chemical_identifier": keys[0]} if len(keys) == 1 else {}
                add_node(nodes, identifier, "Precursor", name, attributes, "L2M3")
                edges.add((mof, relation, identifier))

        if method := row["synthesis_method"]:
            identifier = hashed("M1", method)
            add_node(nodes, identifier, "Method", method, {}, "L2M3")
            edges.add((mof, "hasMethod", identifier))
        for field, operation in OPERATIONS.items():
            if row[field] == "True":
                identifier = hashed("O0", operation)
                add_node(nodes, identifier, "Operation", operation, {}, "L2M3")
                edges.add((mof, "hasOperation", identifier))

        steps = [
            step for name, items in raw.items() if re.fullmatch(r"processes(?:_\d+)?", name)
            for step in items
        ]
        for field, (relation, kind, prefix, unit, boundaries) in CONDITION_RANGES.items():
            if not row[field] or not method:
                continue
            raw_value = normalize(audit[refcode][field + "_raw"])
            matching_methods = {
                normalize(step.get("synthesis method")) for step in steps
                if normalize(step.get(field)) == raw_value
            }
            if matching_methods == {normalize(method)}:
                interval = bisect_right(boundaries, Decimal(row[field]))
                identifier = f"{prefix}{interval + 1:02d}"
                low = boundaries[interval - 1] if interval else None
                high = boundaries[interval] if interval < len(boundaries) else None
                label = f"[{'' if low is None else low}, {'' if high is None else high}) {unit}"
                add_node(nodes, identifier, kind, label, {"lower": low, "upper": high, "unit": unit}, "L2M3")
                edges.add((mof, relation, identifier))
    return edges


def add_node(nodes, identifier, kind, label, properties, source):
    properties = json_text(properties)
    node = nodes.setdefault(identifier, {
        "id": identifier, "type": kind, "label": label, "properties": properties, "source": source,
    })
    if (node["type"], node["properties"]) != (kind, properties):
        raise ValueError(f"Conflicting node definitions for {identifier}")


def geometry(tasks, jobs):
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for index, result in enumerate(pool.map(derive_structure, tasks), 1):
            if index % 500 == 0:
                print(f"CIFs processed: {index}", flush=True)
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    selected = list(selected_rows())
    mofs = {identifier for identifier, _, _ in selected}
    if len(mofs) != len(selected):
        raise ValueError("Duplicate MOF identifiers in the standardized table")
    publication = csv_rows(OUTPUT / "publication_edges.csv")
    papers = {row["tail"] for row in publication if row["head"] in mofs and row["relation"] == "hasPaper"}
    published = {
        (row["head"], row["relation"], row["tail"]): row["source"] for row in publication
        if row["head"] in mofs or row["head"] in papers
    }
    pub_nodes = {value for head, _, tail in published for value in (head, tail)}
    nodes = {row["id"]: row for row in csv_rows(OUTPUT / "publication_nodes.csv") if row["id"] in pub_nodes}
    synthesis = synthesis_edges(selected, nodes)
    provenance = dict(published)
    provenance.update(dict.fromkeys(synthesis, "L2M3"))
    cid_nodes = {identifier for identifier, node in nodes.items() if node["type"] == "Precursor" and identifier.startswith("P1")}
    legacy = legacy_structure(mofs, cid_nodes)
    provenance.update(dict.fromkeys(legacy, "MOFKG-LP"))
    old_mofs = {head for head, _, _ in legacy if head in mofs}
    tasks = [(mof, L2M3 / row["cif_file"]) for mof, row, _ in selected if mof not in old_mofs]
    definitions = {}
    for mof, edges, derived, _, pair_count in geometry(tasks, args.jobs):
        if not pair_count:
            raise ValueError(f"No periodic neighbors found for {mof}")
        provenance.update(dict.fromkeys(edges, SOURCE))
        for identifier, definition in derived.items():
            if definitions.setdefault(identifier, definition) != definition:
                raise ValueError(f"Structure hash collision for {identifier}")

    for edge, source in provenance.items():
        for identifier in (edge[0], edge[2]):
            if identifier in nodes:
                continue
            kind = NODE_TYPES[identifier[0]]
            definition = definitions.get(identifier)
            if definition and kind == "Kernel":
                properties = {"center": definition[0], "neighbors": definition[1]}
            elif definition:
                properties = {"elements_atomic_numbers": definition}
            elif identifier.startswith("K1"):
                # Legacy K100 denotes deuterium.
                properties = {"isotope": "D"} if identifier == "K100" else {"atomic_number": int(identifier[2:])}
            else:
                properties = {}
            add_node(nodes, identifier, kind, identifier, properties, source)

    counts = Counter(relation for _, relation, _ in provenance)
    for relation in ("hasMetal", "hasPaper", "hasKernel", "hasBond"):
        if {head for head, rel, _ in provenance if rel == relation and head in mofs} != mofs:
            raise ValueError(f"MOF coverage incomplete for {relation}")
    for relation in ("hasTemperatureRange", "hasTimeRange"):
        if len({head for head, rel, _ in provenance if rel == relation}) != counts[relation]:
            raise ValueError(f"Duplicate condition labels for {relation}")

    out = OUTPUT / "graph_7160"
    out.mkdir(exist_ok=True)
    with (out / "nodes.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=("id", "type", "label", "properties", "source"))
        writer.writeheader()
        writer.writerows(nodes[identifier] for identifier in sorted(nodes))
    with (out / "triples.tsv").open("w", newline="", encoding="utf-8") as file:
        csv.writer(file, delimiter="\t", lineterminator="\n").writerows(sorted(provenance))
    with (out / "edge_sources.tsv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(("head", "relation", "tail", "source"))
        writer.writerows((*edge, provenance[edge]) for edge in sorted(provenance))
    with (out / "relation_counts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("relation", "edges"))
        writer.writerows(sorted(counts.items()))
    print(f"{len(mofs)} MOFs, {len(nodes)} nodes, {len(provenance)} edges, {len(counts)} predicates")
    print(f"Legacy CIF coverage: {len(old_mofs)} reused, {len(tasks)} regenerated")
    print(f"Confirmed solvent coverage: {len({head for head, relation, _ in synthesis if relation == 'hasSolvent'})}")
    for relation, count in sorted(counts.items()):
        print(relation, count)


if __name__ == "__main__":
    main()
