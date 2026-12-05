"""Build the DOI benchmark graph and a step-level audit of reaction media."""

import csv
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from build_fused_graph import WATER_KEY
from build_publication import L2M3, csv_rows, hashed, json_text
from project_paths import DOI_GROUPED_SPLIT, OUTPUT


VERSION = "graph_7160_filtered_1205_v1"
BASE_GRAPH = OUTPUT / "data_audit" / "graph_7160_filtered"
FINAL_GRAPH = BASE_GRAPH.with_name(VERSION)
RELATIONS = {"solvent": "hasSolvent", "solution": "hasSolution"}
FIELD_ROLES = {
    **RELATIONS,
    "layering solvent": "hasSolvent",
    "diffusion solvent": "hasSolvent",
    "buffer solution": "hasSolution",
}
SOURCE = L2M3 / "ACS_CSD_8790.jsonl"
ALIASES = L2M3 / "ACS_CSD_8790_synonym_mapping.csv"
STANDARDIZED = L2M3 / "ACS_CSD_8790_standardized.csv"
ORIGINAL = L2M3 / "ACS_CSD_8790.csv"
ALT = re.compile(r"\bor\b", re.I)
POST = re.compile(
    r"wash|rins|activat|extract|exchange|purif|separat|filtrat|centrifug|drying|dehydrat|rehydrat|chemical treatment"
)
LATE_CRYSTALLIZATION = {
    "crystallization",
    "recrystallization",
    "evaporation",
    "slow evaporation",
}
ADMIXTURES = {
    "sodium hydroxide": r"\b(?:NaOH|sodium hydroxide)\b",
    "potassium hydroxide": r"\b(?:KOH|potassium hydroxide)\b",
    "lithium hydroxide": r"\b(?:LiOH|lithium hydroxide)\b",
    "tetramethylammonium hydroxide": r"\b(?:TMAOH|tetramethylammonium hydroxide)\b",
    "ammonia": r"\b(?:NH4OH|NH3|ammonia|ammonium hydroxide)\b",
    "nitric acid": r"\b(?:HNO3|nitric acid)\b",
    "hydrochloric acid": r"\b(?:HCl|hydrochloric acid)\b",
    "hydrofluoric acid": r"\b(?:HF|hydrofluoric acid)\b",
    "hydrobromic acid": r"\b(?:HBr|hydrobromic acid)\b",
    "hydroiodic acid": r"\b(?:HI|hydroiodic acid)\b",
    "perchloric acid": r"\b(?:HClO4|perchloric acid)\b",
    "sulfuric acid": r"\b(?:H2SO4|sulf[uU]ric acid)\b",
    "phosphoric acid": r"\b(?:H3PO4|phosphoric acid)\b",
    "tetrafluoroboric acid": r"\b(?:HBF4|tetrafluoroboric acid)\b",
    "triethylamine": r"\b(?:TEA|NEt3|Et3N|triethylamine)\b",
    "triethanolamine": r"\btriethanolamine\b",
    "sodium ethoxide": r"\b(?:NaOEt|sodium ethoxide)\b",
    "acetate salt": r"\b(?:sodium|potassium) acetate\b",
    "acetic acid": r"\b(?:HOAc|CH3COOH|acetic acid)\b",
    "formic acid": r"\b(?:HCOOH|formic acid)\b",
    "propionic anhydride": r"\bpropionic anhydride\b",
    "magnesium sulfate": r"\b(?:MgSO4|magnesium sulfate)\b",
    "sodium sulfate": r"\b(?:Na2SO4|sodium sulfate)\b",
}
ADMIXTURES = {name: re.compile(pattern, re.I) for name, pattern in ADMIXTURES.items()}
DUAL_ROLE = {"acetic acid", "formic acid", "triethylamine"}
KEEP_NAMES = {
    "BuOH": "butanol (isomer unspecified)",
    "DMI": "1,3-dimethyl-2-imidazolidinone",
    "DMPU": "1,3-dimethyl-3,4,5,6-tetrahydro-2(1H)-pyrimidinone",
    "dioxane": "1,4-dioxane",
    "n-heptane": "heptane",
    "DI-water": "water",
}
UNRESOLVED = {
    "alcohol",
    "aqueous solution",
    "glycol",
    "DME",
    "DEA",
    "TPA",
    "TBA",
    "NMA",
    "ether",
}
EXTRA_ALIASES = {
    "aqueous": "water",
    "aq": "water",
    "methanolic": "methanol",
    "ethanolic": "ethanol",
    "DCB": "1,2-dichlorobenzene",
    "NCMe": "acetonitrile",
    "NMP": "N-methyl-2-pyrrolidone",
    "DMAc": "N,N-dimethylacetamide",
    "DMF": "N,N-dimethylformamide",
    "CH2BrCH2CH2Br": "1,3-dibromopropane",
    "C6H5F": "fluorobenzene",
    "C6H5Cl": "chlorobenzene",
    "C6H5Br": "bromobenzene",
    "C6H5I": "iodobenzene",
    "hexanes": "hexanes",
    "N,N-dimethy1acetamide": "N,N-dimethylacetamide",
    "cellosolve": "2-ethoxyethanol",
}
QUALIFIER = re.compile(
    r"^(?:(?:dry|wet|hot|cold|absolute|anhydrous|degassed|deoxygenized|neat|glacial|concentrated)\s+|\d+\s*%\s+)+",
    re.I,
)
CASE_NOTES = {
    "DALQEO": "Compound 1. The deposition, compound and reaction mapping follow L2M3 and exp1202. Original experimental paragraph pending independent verification.",
    "QUCNUY": "Compound 2. The deposition, compound and reaction mapping follow L2M3 and exp1202. Original experimental paragraph pending independent verification.",
    "YICGOI": "Compound 5. The deposition, compound and reaction mapping follow L2M3 and exp1202. Original experimental paragraph pending independent verification.",
}


def key(value):
    return " ".join(str(value).casefold().split())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, header, rows, delimiter=","):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter=delimiter, lineterminator="\n")
        if header:
            writer.writerow(header)
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def read_edges(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return {tuple(row) for row in csv.reader(stream, delimiter="\t")}


def clean_name(name):
    name = QUALIFIER.sub("", name).strip()
    return KEEP_NAMES.get(name, name)


class MediaNames:
    def __init__(self, nodes):
        self.nodes = nodes
        self.identifiers = defaultdict(set)
        self.synonyms = {}
        plain_names = set(EXTRA_ALIASES.values())
        alias_rows = list(csv_rows(ALIASES))
        for row in alias_rows:
            name = row["canonical_name"]
            if row["chemical_identifier"]:
                self.identifiers[name].add(row["chemical_identifier"])
            if row["category"] in RELATIONS:
                self.synonyms[row["category"], key(row["source_name"])] = name
                plain_names.update(re.sub(r" \([0-9:./ ]+\)$", "", name).split(" + "))
        self.labels = {
            key(row["label"]): row["id"]
            for row in nodes.values()
            if row["type"] == "Precursor"
        }
        self.aliases = {
            key(name): clean_name(name)
            for name in sorted(plain_names)
            if re.fullmatch(r"[\w,()± -]+", name)
            and not self.reagents(name)
            and not re.search(r"\b(?:solution|in|mixture|and)\b", name, re.I)
            and clean_name(name) not in UNRESOLVED
        }
        for (field, raw), name in self.synonyms.items():
            if (
                key(name) in self.aliases
                and not self.reagents(raw)
                and not ALT.search(raw)
            ):
                # Only inherit compact aliases. Raw descriptions are parsed as descriptions.
                if re.fullmatch(r"[\w,()± -]+", raw) and not re.search(
                    r"\b(?:solution|in|mixture|and)\b", raw
                ):
                    self.aliases.setdefault(raw, clean_name(name))
        self.aliases.update({key(alias): name for alias, name in EXTRA_ALIASES.items()})
        self.pattern = re.compile(
            r"(?<![\w])(?:"
            + "|".join(map(re.escape, sorted(self.aliases, key=lambda s: (-len(s), s))))
            + r")(?![\w])",
            re.I,
        )

    @staticmethod
    def reagents(text):
        return {name for name, pattern in ADMIXTURES.items() if pattern.search(text)}

    def parse(self, field, raw, compatible_media):
        name = self.synonyms.get((field, key(raw)), raw)
        reagents = self.reagents(raw) | self.reagents(name)
        media = set()
        for expression in (name, raw):
            # Ignore water written only as part of a hydrate formula.
            expression = re.sub(r"[·⋅]\s*\d*\s*H2O\b", "", expression, flags=re.I)
            for match in self.pattern.finditer(expression):
                media.add(self.aliases[key(match.group())])
        if re.search(r"\bhexanes\b", raw, re.I) and not re.search(
            r"\bhexane\b", raw, re.I
        ):
            media.discard("hexane")
        if "wet tetrahydrofuran" in key(raw):
            media.add("tetrahydrofuran")
        if not reagents and name == "aqueous solution":
            media.add("water")
        # Organic acids and amines can also be bulk media. Keep the explicitly
        # neat/concentrated or sole named medium, and flag ambiguous co-media.
        ambiguous = set()
        for reagent in reagents & DUAL_ROLE:
            if not (media or compatible_media) or re.search(
                r"\b(?:neat|88%|glacial)\b", raw, re.I
            ):
                media.add(reagent)
            else:
                ambiguous.add(reagent)
        return media, reagents - media - ambiguous, ambiguous

    def node(self, name):
        if name == "water":
            return "P1962"
        if existing := self.labels.get(key(name)):
            return existing
        identifiers = self.identifiers[name]
        chemical_key = next(iter(identifiers)) if len(identifiers) == 1 else ""
        if chemical_key == WATER_KEY:
            return "P1962"
        node = hashed("P2", chemical_key or name)
        self.nodes.setdefault(
            node,
            dict(
                id=node,
                type="Precursor",
                label=name,
                properties=json_text(
                    {"chemical_identifier": chemical_key} if chemical_key else {}
                ),
                source="L2M3",
            ),
        )
        self.labels[key(name)] = node
        return node


def fields(step, stage):
    for name, value in step.items():
        adjunct = (stage == "post_treatment" and name == "additive") or (
            stage == "pH_adjustment" and name in {"modulator", "additive"}
        )
        if not value or not (
            adjunct or name in FIELD_ROLES or "solvent" in name or "solution" in name
        ):
            continue
        if name == "solvent volume":
            continue
        for index, item in enumerate(value if isinstance(value, list) else [value], 1):
            raw = item.get("name", "") if isinstance(item, dict) else str(item)
            if raw.strip():
                yield name, index, raw, item


def classify_step(method, step, prior, route):
    if method in {"pH adjustment", "acid addition"}:
        return "pH_adjustment"
    if POST.search(method) and method not in {
        "hydrothermal treatment",
        "thermal treatment",
    }:
        return "post_treatment"
    if method in LATE_CRYSTALLIZATION and prior and not step.get("precursor"):
        return "crystallization_after_reaction"
    if route != "processes":
        return "additional_route_unassigned"
    return "reaction"


def clean_record(row, split, names, source_line):
    head = split["mof_id"]
    audit, groups, alternatives = [], [], []
    routes = {
        k: steps
        for k, steps in row["data"].items()
        if re.fullmatch(r"processes(?:_\d+)?", k)
    }
    for route, steps in routes.items():
        prior = False
        for number, step in enumerate(steps, 1):
            method = key(step.get("synthesis method", "")).replace("_", " ")
            stage = classify_step(method, step, prior, route)
            entries = list(fields(step, stage))
            by_relation = defaultdict(list)
            step_id = f"{head}/{route}/{number}"
            known_neighbors = {
                (field, index)
                for field, index, raw, _ in entries
                if field in FIELD_ROLES
                and names.parse(
                    "solution" if FIELD_ROLES[field] == "hasSolution" else "solvent",
                    raw,
                    True,
                )[0]
            }
            for field, index, raw, item in entries:
                relation = FIELD_ROLES.get(field, "")
                stage_role = (
                    stage
                    if relation or stage == "pH_adjustment"
                    else "post_treatment_field"
                )
                source_field = "solution" if relation == "hasSolution" else "solvent"
                parts = ALT.split(raw)
                if key(raw) == "sodium or potassium acetate":
                    parts[0] = "sodium acetate"
                neighboring_medium = bool(known_neighbors - {(field, index)})
                for branch, part in enumerate(parts, 1):
                    media, reagents, ambiguous = names.parse(
                        source_field, part, neighboring_medium
                    )
                    ids = (
                        sorted({names.node(name) for name in media})
                        if stage_role == "reaction" and len(parts) == 1
                        else []
                    )
                    if len(parts) > 1:
                        if relation and stage_role in {
                            "reaction",
                            "crystallization_after_reaction",
                        }:
                            alt_ids = sorted({names.node(name) for name in media})
                            alternatives.append(
                                dict(
                                    step_id=step_id,
                                    relation=relation,
                                    field=field,
                                    item_index=index,
                                    branch=branch,
                                    raw=part.strip(),
                                    component_ids=alt_ids,
                                    stage=stage_role,
                                )
                            )
                        role = (
                            "alternative_condition"
                            if stage_role == "reaction"
                            else stage_role
                        )
                    elif stage_role == "reaction":
                        if ids:
                            by_relation[relation].append((field, index, raw, ids))
                        role = "reaction_medium" if ids else "unresolved_medium"
                        if reagents or ambiguous:
                            role = (
                                "medium_and_additive"
                                if ids
                                else "additive_or_role_uncertain"
                            )
                    else:
                        role = stage_role
                    audit.append(
                        dict(
                            step_id=step_id,
                            method=method,
                            source_field=field,
                            item_index=index,
                            raw_name=raw,
                            source_item=item,
                            stage=stage_role,
                            role=role,
                            branch=branch if len(parts) > 1 else None,
                            alternative_count=len(parts),
                            branch_raw=part.strip(),
                            recognized_media=sorted(media),
                            component_ids=ids if len(parts) == 1 else [],
                            reagent_names=sorted(reagents),
                            dual_role_uncertain=sorted(ambiguous),
                        )
                    )
            for relation, items in by_relation.items():
                phase_separated = bool(re.search(r"layer|diffusion", method))
                if phase_separated:
                    # Media are still observed in the step. Preserve physical phase uncertainty.
                    by_phase = [[item] for item in items]
                else:
                    by_phase = [items]
                for phase, phase_items in enumerate(by_phase, 1):
                    component_ids = sorted(
                        set().union(*(set(item[3]) for item in phase_items))
                    )
                    groups.append(
                        dict(
                            group_id=f"{step_id}/{relation}/{phase}",
                            step_id=step_id,
                            relation=relation,
                            component_ids=component_ids,
                            mixed=len(component_ids) > 1,
                            phase_separated=phase_separated,
                            source_items=[
                                dict(field=f, index=i, raw=raw)
                                for f, i, raw, _ in phase_items
                            ],
                        )
                    )
            prior |= stage == "reaction" and (
                bool(entries) or bool(step.get("precursor"))
            )
    return dict(
        mof_id=head,
        refcode=split["refcode"],
        doi=split["doi"].lower(),
        jsonl_line=source_line,
        material=row["material"],
        raw_steps=routes,
        ccdc_numbers=[
            entry["value"]
            for entry in row["data"].get("ccdc number", ())
            if entry.get("value")
        ],
        liquids=audit,
        media_groups=groups,
        alternatives=alternatives,
        case_mapping=CASE_NOTES.get(split["refcode"], "L2M3 Refcode assignment"),
    )


def main():
    FINAL_GRAPH.mkdir(parents=True, exist_ok=True)
    nodes = {row["id"]: row for row in csv_rows(BASE_GRAPH / "nodes.csv")}
    names = MediaNames(nodes)
    before = read_edges(BASE_GRAPH / "triples.tsv")
    split = {row["refcode"]: row for row in csv_rows(DOI_GROUPED_SPLIT)}
    old_media = {edge for edge in before if edge[1] in RELATIONS.values()}
    original = {row["refcode"]: row["solvent"] for row in csv_rows(ORIGINAL)}
    standardized = {row["refcode"]: row for row in csv_rows(STANDARDIZED)}
    records, added_media = {}, set()
    with SOURCE.open(encoding="utf-8") as stream:
        for line, text in enumerate(stream, 1):
            row = json.loads(text)
            ref = row["material"]["refcode"]
            if ref not in split:
                continue
            record = clean_record(row, split[ref], names, line)
            record["raw_acs_csv_solvent"] = original[ref]
            record["old_standardized_fields"] = {
                name: json.loads(standardized[ref][name]) for name in RELATIONS
            }
            head = record["mof_id"]
            for group in record["media_groups"]:
                added_media.update(
                    (head, group["relation"], tail) for tail in group["component_ids"]
                )
            records[head] = record
    assert set(records) == {row["mof_id"] for row in split.values()}
    final = (before - old_media) | added_media
    assert all(
        not ADMIXTURES[acid].search(nodes[tail]["label"])
        for _, _, tail in added_media
        for acid in ("sodium hydroxide", "potassium hydroxide")
    )
    removed = old_media - added_media
    added = added_media - old_media
    changes = []
    for head, rel, tail in sorted(removed | added):
        label = nodes[tail]["label"]
        record = records[head]
        present = (head, rel, tail) in added
        if present:
            supports = [
                g["group_id"]
                for g in record["media_groups"]
                if g["relation"] == rel and tail in g["component_ids"]
            ]
            reason = "verified_reaction_step_component"
        else:
            matched_items = [
                item
                for item in record["liquids"]
                if clean_name(label)
                in item["reagent_names"]
                + item["dual_role_uncertain"]
                + item["recognized_media"]
            ]
            supports = [
                f"{item['step_id']}/{item['source_field']}/{item['item_index']}"
                for item in matched_items
            ]
            if names.reagents(label) and label not in DUAL_ROLE:
                reason = "reagent_excluded_from_medium"
            elif any(tail in g["component_ids"] for g in record["media_groups"]):
                reason = "relation_corrected_to_source_field"
            elif label in DUAL_ROLE:
                reason = "dual_role_or_context_not_established"
            elif label != clean_name(label):
                reason = "solvent_name_standardized"
            elif supports:
                reason = "source_roles=" + "|".join(
                    sorted({item["role"] for item in matched_items})
                )
            else:
                reason = "no_matching_reaction_medium_in_source_steps"
        changes.append(
            (
                head,
                record["refcode"],
                record["doi"],
                rel,
                tail,
                label,
                "added" if present else "removed",
                reason,
                json_text(supports),
                record["jsonl_line"],
            )
        )
    support = defaultdict(list)
    for head, rel, tail in added_media:
        support[head, rel].append(tail)
    endpoints = {node for head, _, tail in final for node in (head, tail)}
    # Alternative-only labels are available for auditing, but do not enter the graph inventory.
    for head in sorted(records):
        properties = json.loads(nodes[head]["properties"])
        properties.update(
            {
                field: sorted(nodes[tail]["label"] for tail in support[head, rel])
                for field, rel in RELATIONS.items()
            }
        )
        nodes[head]["properties"] = json_text(properties)
    write_csv(FINAL_GRAPH / "triples.tsv", None, sorted(final), "\t")
    write_csv(
        FINAL_GRAPH / "nodes.csv",
        ("id", "type", "label", "properties", "source"),
        (tuple(nodes[node].values()) for node in sorted(endpoints)),
    )
    write_csv(
        FINAL_GRAPH / "medium_labels.csv",
        ("tail_id", "label", "in_final_graph"),
        (
            (node, nodes[node]["label"], int(node in endpoints))
            for node in sorted(
                {tail for _, _, tail in added_media}
                | {
                    tail
                    for record in records.values()
                    for alt in record["alternatives"]
                    for tail in alt["component_ids"]
                }
            )
        ),
    )
    with (FINAL_GRAPH / "source_steps.jsonl").open("w", encoding="utf-8") as stream:
        for head in sorted(records):
            stream.write(json_text(records[head]) + "\n")
    write_csv(
        FINAL_GRAPH / "edge_changes.csv",
        (
            "mof_id",
            "refcode",
            "doi",
            "relation",
            "tail_id",
            "label",
            "change",
            "reason",
            "source_item_ids_json",
            "source_jsonl_line",
        ),
        changes,
    )
    counts = [
        Counter(rel for _, rel, _ in edges) for edges in (before, final, removed, added)
    ]
    write_csv(
        FINAL_GRAPH / "relation_counts.csv",
        ("relation", "before", "after", "removed", "added"),
        ((rel, *(c[rel] for c in counts)) for rel in sorted(counts[0] | counts[1])),
    )
    root = Path(__file__).resolve().parents[1]
    write_json(
        FINAL_GRAPH / "manifest.json",
        dict(
            version=VERSION,
            base_git_revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip(),
            files={
                str(path.relative_to(root)): digest(path)
                for path in (
                    BASE_GRAPH / "nodes.csv",
                    BASE_GRAPH / "triples.tsv",
                    SOURCE,
                    ALIASES,
                    STANDARDIZED,
                    ORIGINAL,
                    DOI_GROUPED_SPLIT,
                    Path(__file__).resolve(),
                    *(
                        FINAL_GRAPH / filename
                        for filename in (
                            "nodes.csv",
                            "triples.tsv",
                            "medium_labels.csv",
                            "source_steps.jsonl",
                            "edge_changes.csv",
                            "relation_counts.csv",
                        )
                    ),
                )
            },
            nodes=len(endpoints),
            edges_before=len(before),
            edges_after=len(final),
            mofs=len(records),
            relations=sorted(counts[1]),
            hydroxide_counts={
                relation: {
                    acid: [
                        sum(
                            r == relation
                            and bool(ADMIXTURES[acid].search(nodes[t]["label"]))
                            for _, r, t in edges
                        )
                        for edges in (before, final)
                    ]
                    for acid in ("sodium hydroxide", "potassium hydroxide")
                }
                for relation in RELATIONS.values()
            },
            liquid_roles=dict(
                Counter(
                    item["role"]
                    for record in records.values()
                    for item in record["liquids"]
                )
            ),
        ),
    )


if __name__ == "__main__":
    main()
