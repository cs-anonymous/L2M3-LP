"""Export the L2M3 publication graph and synthesis completeness audit."""

import csv
import hashlib
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


from project_paths import GRAPH_DATA as OUTPUT, L2M3_DATA as L2M3, PROJECT_ROOT


LEGACY = PROJECT_ROOT.parent / "mofkg-lp"
MOF_GRAPH = LEGACY / "data" / "MOF-full"
INPUT_FIELDS = ("solution", "solvent", "metal_precursors", "organic_ligands", "other_precursors")
SCALAR_FIELDS = ("synthesis_method", "temperature", "time", "pressure")
OPERATION_FIELDS = ("cooling", "pH_adjustment", "washing", "filtration", "drying")
# Some L2M3 material-shape values describe topology or coordination geometry.
CRYSTAL_SHAPES = {
    "acicular", "block", "blocks", "colorless needle", "colorless tablet",
    "column", "cuboid", "lozenge", "needle", "needles", "pale yellow prism",
    "parallelepiped", "plate", "plates", "platelet", "prism", "prisms",
    "prismatic", "tablet", "tablets", "tabular", "yellow prism",
}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def json_lines(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def write_csv(filename, rows):
    with (OUTPUT / filename).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def clean(value):
    return " ".join(html.unescape(value or "").split())


def hashed(prefix, value, length=10):
    return prefix + hashlib.md5(value.encode("utf-8")).hexdigest()[-length:]


def doi_key(value):
    return value.strip().lower()


def entries(item, key):
    return [str(v["value"]).strip() for v in item.get(key, []) if v.get("value") is not None]


def legacy_publication_edges(mof_ids, paper_ids):
    edges = defaultdict(lambda: defaultdict(set))
    for name in ("train.txt", "valid.txt", "test.txt"):
        with (MOF_GRAPH / name).open(encoding="utf-8") as file:
            for line in file:
                head, relation, tail = line.rstrip("\r\n").split("\t")
                if relation in {"hasPaper", "hasColor", "hasHabit"} and head in mof_ids:
                    edges[relation][head].add(tail)
                elif relation == "hasJournal" and head in paper_ids:
                    edges[relation][head].add(tail)
    return edges


def original_cif_details(refcodes):
    by_refcode = {}
    habit_labels = {}
    for path in sorted((LEGACY / "RelationPrediction" / "data").rglob("*.cif")):
        text = path.read_text(encoding="utf-8", errors="replace")
        fields = {}
        for tag in (
            "_database_code_CSD", "_database_code_depnum_ccdc_archive",
            "_journal_paper_doi", "_exptl_crystal_description",
        ):
            match = re.search(r"^" + tag + r"[ \t]+([^\n]+)", text, flags=re.MULTILINE)
            if match:
                fields[tag] = match[1].strip().strip("'\"")
        refcode = fields.get("_database_code_CSD", "").upper()
        habit = fields.get("_exptl_crystal_description")
        if habit and habit not in {"?", "."}:
            habit_labels[hashed("H0", habit)] = habit
        if refcode in refcodes and fields.get("_journal_paper_doi"):
            deposit = re.fullmatch(r"CCDC\s+(\d+)", fields.get("_database_code_depnum_ccdc_archive", ""))
            by_refcode[refcode] = {
                "doi": doi_key(fields["_journal_paper_doi"]),
                "ccdc_number": deposit[1] if deposit else "",
                "habit": habit if habit not in {"?", "."} else None,
                "path": str(path.relative_to(PROJECT_ROOT.parent)),
            }
    return by_refcode, habit_labels


def synthesis_audit(rows, original, ligand_candidates):
    audit = []
    for row in rows:
        values = {key: bool(json.loads(row[key])) for key in INPUT_FIELDS + ("precursors", "amount")}
        values.update({field: bool(row[field].strip()) for field in SCALAR_FIELDS})
        operations = [field for field in OPERATION_FIELDS if row[field] == "True"]
        solvent_or_solution = values["solution"] or values["solvent"]
        metal_and_ligand = values["metal_precursors"] and values["organic_ligands"]
        both_conditions = values["temperature"] and values["time"]
        has_synthesis = any(values[field] for field in INPUT_FIELDS + SCALAR_FIELDS) or bool(operations)
        raw = original[row["refcode"]]["data"]
        ligand_status = ligand_candidates[row["refcode"]]
        audit.append({
            "refcode": row["refcode"],
            "doi": row["doi"],
            **{f"has_{key}": value for key, value in values.items()},
            "has_solvent_or_solution": solvent_or_solution,
            "has_metal_and_ligand": metal_and_ligand,
            "has_temperature_and_time": both_conditions,
            "has_three_input_roles": solvent_or_solution and metal_and_ligand,
            "has_three_input_roles_and_conditions": solvent_or_solution and metal_and_ligand and both_conditions,
            "positive_operation_flags": json_text(operations),
            "has_any_synthesis_evidence": has_synthesis,
            "original_ligand_candidates": sum(ligand_status.values()),
            "ligand_context_codes_removed": (
                ligand_status["removed_context_code"] + ligand_status["removed_unexpanded_code"]
            ),
            "ligand_unresolved_removed": ligand_status["removed_unresolved"],
            "raw_process_count": sum(
                len(value) for key, value in raw.items() if re.fullmatch(r"processes(?:_\d+)?", key)
            ),
        })
    return audit


def build_graph(rows, original, papers, old_edges, original_cifs, habit_labels):
    nodes = {}
    edges = {}

    def add_node(node_id, kind, label, properties, source):
        previous = nodes.setdefault(node_id, {
            "id": node_id, "type": kind, "label": label,
            "properties": json_text(properties), "source": source,
        })
        if previous["type"] != kind or previous["properties"] != json_text(properties):
            raise ValueError(f"Node ID collision for {node_id}")

    def add_edge(head, relation, tail, source, position=""):
        key = head, relation, tail
        if key in edges and position:
            positions = edges[key]["author_position"]
            edges[key]["author_position"] = f"{positions},{position}"
        else:
            edges[key] = {
                "head": head, "relation": relation, "tail": tail,
                "source": source, "author_position": position,
            }

    paper_id_to_doi = {hashed("P0", doi): doi for doi in papers}
    if len(paper_id_to_doi) != len(papers):
        raise ValueError("Paper hash collision")
    journal_keys = {doi: tuple(sorted(work["ISSN"])) for doi, work in papers.items()}
    prior_journals = defaultdict(set)
    for paper_id, journal_ids in old_edges["hasJournal"].items():
        prior_journals[journal_keys[paper_id_to_doi[paper_id]]].update(journal_ids)
    legacy_journal_uses = Counter(
        identifier for identifiers in prior_journals.values() for identifier in identifiers
    )

    for doi, work in sorted(papers.items()):
        paper_id = hashed("P0", doi)
        title = clean(work["title"][0])
        add_node(paper_id, "Paper", title, {
            "doi": doi, "issued": work["issued"]["date-parts"][0],
            "publisher": work["publisher"], "crossref_type": work["type"],
        }, "Crossref")
        issns = journal_keys[doi]
        journal_name = clean(work["container-title"][0])
        reusable = {
            identifier for identifier in prior_journals[issns]
            if legacy_journal_uses[identifier] == 1
        }
        journal_id = next(iter(reusable)) if len(reusable) == 1 else hashed("J1", issns[0])
        add_node(journal_id, "Journal", journal_name, {"issn": issns}, "Crossref")
        journal_source = "Crossref;MOFKG-LP" if journal_id.startswith("J0") else "Crossref"
        add_edge(paper_id, "hasJournal", journal_id, journal_source)

        for position, author in enumerate(work["author"], 1):
            name = clean(author.get("name") or " ".join([
                author.get("given", ""), author.get("family", ""), author.get("suffix", ""),
            ]))
            if not name:
                continue
            orcid = author.get("ORCID", "").removeprefix("https://orcid.org/").removeprefix("http://orcid.org/")
            if orcid and re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", orcid):
                author_id = hashed("A1", orcid)
                attributes = {"orcid": orcid}
            else:
                author_id = hashed("A2", f"{doi}:{position}")
                attributes = {"paper_doi": doi, "position": position}
            add_node(author_id, "Author", name, attributes, "Crossref")
            add_edge(paper_id, "hasAuthor", author_id, "Crossref", str(position))

    records = []
    for row in rows:
        refcode = row["refcode"]
        doi = doi_key(row["doi"])
        mof_id = "M0" + refcode
        paper_id = hashed("P0", doi)
        raw_record = original[refcode]
        if doi_key(raw_record["doi"]) != doi or not (L2M3 / row["cif_file"]).is_file():
            raise ValueError(f"Invalid local Refcode join for {refcode}")
        raw = raw_record["data"]
        original_cif = original_cifs.get(refcode, {})
        if original_cif and original_cif["doi"] != doi:
            raise ValueError(f"Original CIF DOI mismatch for {refcode}")
        deposits = [value for value in entries(raw, "ccdc number") if value.isdigit()]
        deposit = deposits[0] if deposits else original_cif.get("ccdc_number", "")
        if original_cif.get("ccdc_number") and original_cif["ccdc_number"] != deposit:
            raise ValueError(f"Original CIF CCDC number mismatch for {refcode}")
        add_node(mof_id, "MOF", refcode, {
            "refcode": refcode, "ccdc_number": deposit, "cif_file": "../" + row["cif_file"],
        }, "L2M3")
        old_papers = old_edges["hasPaper"][mof_id]
        if old_papers and old_papers != {paper_id}:
            raise ValueError(f"Historical hasPaper mismatch for {refcode}")
        add_edge(mof_id, "hasPaper", paper_id, "L2M3;MOFKG-LP" if old_papers else "L2M3")

        colors = entries(raw, "material color")
        color_ids = set()
        for color in colors:
            color_id = hashed("C0", color)
            color_ids.add(color_id)
            add_node(color_id, "Color", color, {}, "L2M3")
            source = "L2M3;MOFKG-LP" if color_id in old_edges["hasColor"][mof_id] else "L2M3"
            add_edge(mof_id, "hasColor", color_id, source)
        if old_edges["hasColor"][mof_id] - color_ids:
            raise ValueError(f"Historical hasColor mismatch for {refcode}")

        shapes = entries(raw, "material shape")
        explicit_habits = entries(raw, "crystal habit")
        raw_habits = explicit_habits + [shape for shape in shapes if shape in CRYSTAL_SHAPES]
        legacy_habits = old_edges["hasHabit"][mof_id]
        observed_labels = {hashed("H0", label): label for label in raw_habits}
        habit_ids = set(legacy_habits)
        if legacy_habits:
            for habit_id in legacy_habits:
                label = observed_labels.get(habit_id) or habit_labels.get(habit_id, "")
                add_node(habit_id, "Habit", label, {}, "MOFKG-LP")
                if label and not nodes[habit_id]["label"]:
                    nodes[habit_id]["label"] = label
                add_edge(mof_id, "hasHabit", habit_id, "MOFKG-LP")
        else:
            if original_cif.get("habit"):
                observed_labels = {hashed("H0", original_cif["habit"]): original_cif["habit"]}
                habit_source = "CSD CIF"
            else:
                habit_source = "L2M3"
            for habit_id, label in observed_labels.items():
                habit_ids.add(habit_id)
                add_node(habit_id, "Habit", label, {}, habit_source)
                if not nodes[habit_id]["label"]:
                    nodes[habit_id]["label"] = label
                add_edge(mof_id, "hasHabit", habit_id, habit_source)

        records.append({
            "refcode": refcode, "doi": doi, "ccdc_number": deposit, "mof_id": mof_id,
            "paper_id": paper_id, "cleaned_cif_file": "../l2m3/" + row["cif_file"],
            "original_csd_cif_in_legacy_repo": "../../../" + original_cif["path"] if original_cif else "",
            "matches_legacy_hasPaper": bool(old_papers),
            "colors_from_l2m3": json_text(colors),
            "material_shape_from_l2m3": json_text(shapes),
            "crystal_habit_from_l2m3": json_text(explicit_habits),
            "habit_ids": json_text(sorted(habit_ids)),
        })
    return records, nodes, edges


def main():
    rows = csv_rows(L2M3 / "ACS_CSD_8790_standardized.csv")
    original_records = json_lines(L2M3 / "ACS_CSD_8790.jsonl")
    original = {record["material"]["refcode"]: record for record in original_records}
    papers = {doi_key(work["DOI"]): work for work in json_lines(OUTPUT / "crossref_works.jsonl")}
    refcodes = {row["refcode"] for row in rows}
    if len(refcodes) != len(rows) or refcodes != original.keys():
        raise ValueError("Raw and standardized Refcode sets differ")
    if {doi_key(row["doi"]) for row in rows} != papers.keys():
        raise ValueError("Crossref DOI coverage mismatch")
    assets = PROJECT_ROOT.parent / "L2M3-master" / "assets" / "doi_refcode_list.json"
    with assets.open(encoding="utf-8") as file:
        pairs = {(item["refcode"].upper(), doi_key(item.get("doi") or "")) for item in json.load(file)}
    if any((row["refcode"], doi_key(row["doi"])) not in pairs for row in rows):
        raise ValueError("Refcode–DOI pair absent from the L2M3 CSD mapping")
    old_edges = legacy_publication_edges(
        {"M0" + refcode for refcode in refcodes}, {hashed("P0", doi) for doi in papers},
    )
    original_cifs, habit_labels = original_cif_details(refcodes)
    records, nodes, edges = build_graph(rows, original, papers, old_edges, original_cifs, habit_labels)
    if any(head not in nodes or tail not in nodes for head, _, tail in edges):
        raise ValueError("Missing entity for a publication triple")
    ligand_candidates = defaultdict(Counter)
    for relation in csv_rows(L2M3 / "ACS_CSD_8790_relation_audit.csv"):
        if relation["category"] == "organic_ligands":
            ligand_candidates[relation["refcode"]][relation["status"]] += 1
    audit = synthesis_audit(rows, original, ligand_candidates)

    write_csv("csd_records.csv", records)
    write_csv("publication_nodes.csv", [nodes[node_id] for node_id in sorted(nodes)])
    write_csv("publication_edges.csv", [edges[edge] for edge in sorted(edges)])
    with (OUTPUT / "publication_triples.tsv").open("w", encoding="utf-8", newline="") as file:
        csv.writer(file, delimiter="\t", lineterminator="\n").writerows(sorted(edges))
    write_csv("synthesis_coverage_audit.csv", audit)
    print("Nodes", Counter(node["type"] for node in nodes.values()))
    print("Edges", Counter(relation for _, relation, _ in edges))
    print("Covered heads", {r: len({h for h, rel, _ in edges if rel == r}) for r in sorted({e[1] for e in edges})})
    print("Original CIFs matched", len(original_cifs))
    print("CCDC numbers", sum(bool(record["ccdc_number"]) for record in records))
    print("Habit nodes with labels", sum(n["type"] == "Habit" and bool(n["label"]) for n in nodes.values()))
    print("Synthesis coverage", {key: sum(row[key] for row in audit) for key in audit[0] if key.startswith("has_")})
    print("Rows without synthesis evidence with raw procedures", sum(
        not row["has_any_synthesis_evidence"] and row["raw_process_count"] > 0 for row in audit
    ))


if __name__ == "__main__":
    main()
