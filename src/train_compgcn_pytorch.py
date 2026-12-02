"""Train CompGCN–ComplEx to fill the withheld synthesis zone of each query MOF."""

import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


from project_paths import GRAPH, PAPER_OVERLAP_SPLIT, RUNS
MODES = {"S": {"hasBond", "hasKernel", "subKernel"},
         "P": {"hasPaper", "hasAuthor", "hasJournal", "hasColor", "hasHabit"},
         "SP": {"hasBond", "hasKernel", "subKernel",
                "hasPaper", "hasAuthor", "hasJournal", "hasColor", "hasHabit"}}
TARGET_RELATIONS = (
    "hasMetal", "hasLinker", "hasSolvent", "hasMethod",
    "hasOperation", "hasOtherPrecursor", "hasTemperatureRange", "hasTimeRange", "hasSolution",
)
SPLIT_FILE = PAPER_OVERLAP_SPLIT


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def read_triples(path):
    with path.open(encoding="utf-8") as file:
        return [tuple(row) for row in csv.reader(file, delimiter="\t")]


def selected_mofs(split_rows, column):
    return {row["mof_id"] for row in split_rows if row[column]}


def select_input_edges(mode, mofs, publication_edges, structure_edges):
    if mode == "N":
        return set()

    if mode == "S":
        index = defaultdict(list)
        for edge in structure_edges:
            index[edge[0]].append(edge)
        result = set()
        pending = []
        for edge in structure_edges:
            if edge[0] in mofs and edge[1] in {"hasBond", "hasKernel"}:
                result.add(edge)
                pending.append(edge[2])
        reached = set()
        while pending:
            head = pending.pop()
            if head in reached:
                continue
            reached.add(head)
            for edge in index[head]:
                if edge[1] in {"hasKernel", "subKernel"} and edge not in result:
                    result.add(edge)
                    if edge[2].startswith("K"):
                        pending.append(edge[2])
        return result

    if mode in {"P", "SP"}:
        paper_edges = defaultdict(list)
        result = set()
        papers = set()
        for head, relation, tail in publication_edges:
            if relation in {"hasPaper", "hasColor", "hasHabit"} and head in mofs:
                result.add((head, relation, tail))
                if relation == "hasPaper":
                    papers.add(tail)
            elif relation in {"hasAuthor", "hasJournal"}:
                paper_edges[head].append((head, relation, tail))
        for paper in papers:
            result.update(paper_edges[paper])
        if mode == "P":
            return result

    index = defaultdict(list)
    for edge in structure_edges:
        index[edge[0]].append(edge)
    pending = []
    result = set()
    for edge in structure_edges:
        if edge[0] in mofs and edge[1] in {"hasBond", "hasKernel"}:
            result.add(edge)
            pending.append(edge[2])
    reached = set()
    while pending:
        head = pending.pop()
        if head in reached:
            continue
        reached.add(head)
        for edge in index[head]:
            if edge[1] in {"hasKernel", "subKernel"} and edge not in result:
                result.add(edge)
                if edge[2].startswith("K"):
                    pending.append(edge[2])
    return result | select_input_edges("P", mofs, publication_edges, [])


def add_reverse_edges(edges):
    relation_names = sorted({relation for _, relation, _ in edges})
    relation_ids = {relation: index for index, relation in enumerate(relation_names)}
    src, dst, rel = [], [], []
    for head, relation, tail in sorted(edges):
        head_id = len(src)
        source = head
        target = tail
        # Node ID maps are applied by the caller.
        src.append((source, relation_ids[relation]))
        dst.append(target)
    return relation_ids


class CompGCNLayer(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.forward_projection = nn.Linear(width, width)
        self.reverse_projection = nn.Linear(width, width)
        self.self_projection = nn.Linear(width, width)
        self.relation_projection = nn.Linear(width, width)
        self.loop_relation = nn.Parameter(torch.zeros(width))
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, relation_features, src, dst, relation, norm, forward_count):
        composed = x[src] - relation_features[relation]
        message = torch.empty_like(composed)
        forward = relation < forward_count
        if forward.any():
            message[forward] = self.forward_projection(composed[forward])
        reverse = ~forward
        if reverse.any():
            message[reverse] = self.reverse_projection(composed[reverse])
        aggregate = x.new_zeros(x.shape)
        aggregate.index_add_(0, dst, message * norm.unsqueeze(-1))
        self_message = self.self_projection(x - self.loop_relation)
        output = (aggregate + self_message) / 2.0
        output = self.norm(output)
        output = torch.tanh(output)
        output = self.dropout(output)
        return output, self.relation_projection(relation_features)


class GraphComplEx(nn.Module):
    def __init__(self, node_count, type_count, identity_mask, width):
        super().__init__()
        self.node_type = nn.Embedding(type_count, width)
        self.node_identity = nn.Embedding(node_count, width)
        nn.init.xavier_uniform_(self.node_type.weight)
        nn.init.zeros_(self.node_identity.weight)
        self.register_buffer("identity_mask", identity_mask.float().unsqueeze(-1))

    def init_decoder(self, node_count, width):
        self.head_projection = nn.Linear(width, 128)
        self.tail_embedding = nn.Parameter(torch.empty(node_count, 128))
        self.target_relation = nn.Parameter(torch.empty(len(TARGET_RELATIONS), 128))
        nn.init.xavier_uniform_(self.tail_embedding)
        nn.init.xavier_uniform_(self.target_relation)

    def initial_features(self, node_types):
        return self.node_type(node_types) + self.node_identity.weight * self.identity_mask

    def score_pairs(self, heads, relation, tails):
        h = heads.reshape(-1, 2, 64)
        r = self.target_relation[relation].reshape(-1, 2, 64)
        t = tails.reshape(-1, 2, 64)
        hr_real = h[:, 0] * r[:, 0] - h[:, 1] * r[:, 1]
        hr_imag = h[:, 0] * r[:, 1] + h[:, 1] * r[:, 0]
        return (hr_real * t[:, 0] + hr_imag * t[:, 1]).sum(dim=-1)

    def score_all(self, heads, relation, candidate_tail_ids):
        h = heads.reshape(-1, 2, 64)
        r = self.target_relation[relation].reshape(1, 2, 64)
        tails = self.tail_embedding[candidate_tail_ids].reshape(-1, 2, 64)
        hr_real = h[:, 0] * r[:, 0] - h[:, 1] * r[:, 1]
        hr_imag = h[:, 0] * r[:, 1] + h[:, 1] * r[:, 0]
        return hr_real @ tails[:, 0].T + hr_imag @ tails[:, 1].T


class CompGCN(GraphComplEx):
    def __init__(self, node_count, type_count, relation_count, forward_count,
                 identity_mask, width=128, bases=16, dropout=0.2, layer_count=2):
        super().__init__(node_count, type_count, identity_mask, width)
        self.forward_count = forward_count
        self.relation_base = nn.Parameter(torch.empty(bases, width))
        self.relation_coeff = nn.Parameter(torch.empty(relation_count, bases))
        nn.init.xavier_uniform_(self.relation_base)
        nn.init.xavier_uniform_(self.relation_coeff)
        self.layers = nn.ModuleList([
            CompGCNLayer(width, dropout) for _ in range(layer_count)
        ])
        self.init_decoder(node_count, width)

    def encode(self, node_types, src, dst, relation, norm, forward_relation):
        x = self.initial_features(node_types)
        relation_features = self.relation_coeff @ self.relation_base
        for layer in self.layers:
            x, relation_features = layer(
                x, relation_features, src, dst, relation, norm, forward_relation
            )
        return self.head_projection(x)


def build_graph(mode, split_rows, input_mofs, publication_edges, structure_edges,
                node_properties, synthesis_edges=()):
    context_edges = select_input_edges(mode, input_mofs, publication_edges, structure_edges)
    synthesis_edges = set(synthesis_edges)
    selected_edges = context_edges | synthesis_edges
    synthesis_tails = {tail for _, _, tail in synthesis_edges}
    node_ids = set(input_mofs)
    for head, _, tail in selected_edges:
        node_ids.add(head)
        node_ids.add(tail)
    node_types_by_id = {
        identifier: row["type"] for identifier, row in node_properties.items()
    }
    for identifier in node_ids:
        if identifier not in node_types_by_id:
            if identifier.startswith("B1"):
                node_types_by_id[identifier] = "Bond"
            elif identifier.startswith("K"):
                node_types_by_id[identifier] = "Kernel"
            else:
                raise ValueError(f"No node type for {identifier}")

    type_names = sorted({node_types_by_id[node] for node in node_ids})
    type_map = {name: index for index, name in enumerate(type_names)}
    node_map = {node: index for index, node in enumerate(sorted(node_ids))}
    all_relations = sorted({relation for _, relation, _ in selected_edges})
    relation_map = {name: index for index, name in enumerate(all_relations)}
    edge_src, edge_dst, edge_type, synthesis_owner = [], [], [], []
    for head, relation, tail in sorted(selected_edges):
        h, t, r = node_map[head], node_map[tail], relation_map[relation]
        edge_src.extend((h, t))
        edge_dst.extend((t, h))
        edge_type.extend((r, r + len(all_relations)))
        owner = h if (head, relation, tail) in synthesis_edges else -1
        synthesis_owner.extend((owner, owner))
    forward_count = len(all_relations)
    relation_count = forward_count * 2

    node_rows = [node_properties.get(node, {}) for node in node_map]
    node_type_ids = torch.tensor([
        type_map[node_types_by_id[node]] for node in node_map
    ], dtype=torch.long)
    identity_types = {"Bond", "Kernel", "Journal", "Color", "Habit"}
    identity_mask = torch.tensor([
        node in synthesis_tails or node_types_by_id[node] in identity_types
        or (
            node_types_by_id[node] == "Author"
            and "orcid" in json.loads(node_rows[index].get("properties", "{}"))
        )
        for index, node in enumerate(node_map)
    ], dtype=torch.bool)

    src = torch.tensor(edge_src, dtype=torch.long)
    dst = torch.tensor(edge_dst, dtype=torch.long)
    relation = torch.tensor(edge_type, dtype=torch.long)
    out_degree = torch.bincount(src, minlength=len(node_map)).clamp_min(1)
    in_degree = torch.bincount(dst, minlength=len(node_map)).clamp_min(1)
    norm = out_degree[src].float().rsqrt() * in_degree[dst].float().rsqrt()
    split_data = {row["mof_id"]: row for row in split_rows}
    return {
        "node_map": node_map,
        "node_type_ids": node_type_ids,
        "identity_mask": identity_mask,
        "src": src,
        "dst": dst,
        "edge_relation": relation,
        "edge_norm": norm,
        "synthesis_owner": torch.tensor(synthesis_owner, dtype=torch.long),
        "input_counts": dict(Counter(relation for _, relation, _ in selected_edges)),
        "synthesis_mof_count": len({head for head, _, _ in synthesis_edges}),
        "type_count": len(type_names),
        "relation_count": relation_count,
        "forward_count": forward_count,
        "relations": all_relations,
        "mofs": input_mofs,
        "split_data": split_data,
    }


def mask_query_synthesis(graph, query_heads):
    """Remove both directions of all synthesis relations owned by query MOFs."""
    owners = graph["synthesis_owner"]
    private = torch.zeros(len(graph["node_map"]) + 1, dtype=torch.bool, device=owners.device)
    query_ids = [graph["node_map"][head] for head in query_heads]
    private[query_ids] = True
    # The last entry stays false and is indexed by the -1 owner of context edges.
    keep = ~private[owners]
    src, dst = graph["src"][keep], graph["dst"][keep]
    node_count = len(graph["node_map"])
    out_degree = torch.bincount(src, minlength=node_count).clamp_min(1)
    in_degree = torch.bincount(dst, minlength=node_count).clamp_min(1)
    return {
        **graph,
        "src": src,
        "dst": dst,
        "edge_relation": graph["edge_relation"][keep],
        "edge_norm": out_degree[src].float().rsqrt() * in_degree[dst].float().rsqrt(),
        "synthesis_owner": owners[keep],
    }


def select_synthesis_context(triples, known_mofs):
    return {
        (head, relation, tail) for head, relation, tail in triples
        if head in known_mofs and relation in TARGET_RELATIONS
    }


def training_queries(train_heads, train_edges, seed):
    """Divide the training MOFs into rotating query groups."""
    heads = sorted(train_heads)
    random.Random(seed).shuffle(heads)
    groups = []
    for offset in range(min(5, len(heads))):
        query_heads = set(heads[offset::5])
        groups.append((query_heads, {
            relation: [(head, tail) for head, tail in pairs if head in query_heads]
            for relation, pairs in train_edges.items()
        }))
    return groups


def select_target_edges(triples, train_heads, validation_heads, test_heads):
    result = defaultdict(lambda: {"train": [], "validation": [], "test": []})
    for head, relation, tail in triples:
        if relation not in TARGET_RELATIONS:
            continue
        if head in train_heads:
            result[relation]["train"].append((head, tail))
        elif head in validation_heads:
            result[relation]["validation"].append((head, tail))
        elif head in test_heads:
            result[relation]["test"].append((head, tail))
    return result


def metric_for_split(model, graph, edges, candidate_tails, all_true, device, head_batch=512):
    head_ids = graph["node_map"]
    metrics = {}
    model.eval()
    with torch.no_grad():
        encoded = model.encode(
            graph["node_type_ids"].to(device),
            graph["src"].to(device),
            graph["dst"].to(device),
            graph["edge_relation"].to(device),
            graph["edge_norm"].to(device),
            graph["forward_count"],
        )
        for relation_index, relation_name in enumerate(TARGET_RELATIONS):
            candidates = candidate_tails.get(relation_name, [])
            truth = edges[relation_name]
            covered = [(head, tail) for head, tail in truth if tail in candidates]
            if not covered or not candidates:
                metrics[relation_name] = {
                    "positive_edges": len(truth), "covered_edges": len(covered),
                    "coverage": 0.0, "mrr": None, "hits1": None,
                    "hits3": None, "hits10": None,
                }
                continue
            candidate_indices = torch.tensor(
                [graph["tail_map"][tail] for tail in candidates], device=device
            )
            rows = defaultdict(list)
            for head, tail in covered:
                rows[head].append(tail)
            ranks = []
            head_list = list(rows)
            for start in range(0, len(head_list), head_batch):
                current = head_list[start:start + head_batch]
                head_idx = torch.tensor(
                    [head_ids[head] for head in current], device=device
                )
                scores = model.score_all(encoded[head_idx], relation_index, candidate_indices)
                for row, head in enumerate(current):
                    true_tails = set(rows[head])
                    for tail in true_tails:
                        candidate_column = graph["tail_candidate_index"][relation_name][tail]
                        target_score = scores[row, candidate_column]
                        adjusted = scores[row].clone()
                        for other in true_tails:
                            if other != tail:
                                adjusted[graph["tail_candidate_index"][relation_name][other]] = -torch.inf
                        rank = 1 + (adjusted > target_score).sum().item()
                        ranks.append(rank)
            rank_tensor = torch.tensor(ranks, dtype=torch.float32)
            metrics[relation_name] = {
                "positive_edges": len(truth),
                "covered_edges": len(covered),
                "coverage": len(covered) / max(1, len(truth)),
                "mrr": (1.0 / rank_tensor).mean().item(),
                "hits1": (rank_tensor <= 1).float().mean().item(),
                "hits3": (rank_tensor <= 3).float().mean().item(),
                "hits10": (rank_tensor <= 10).float().mean().item(),
            }
    valid_mrr = [item["mrr"] for item in metrics.values() if item["mrr"] is not None]
    macro_mrr = sum(valid_mrr) / len(valid_mrr) if valid_mrr else 0.0
    return macro_mrr, metrics


def train_epoch(model, graph, train_edges, candidate_tails, train_known, optimizer,
                device, negatives, seed):
    model.train()
    encoded = model.encode(
        graph["node_type_ids"].to(device),
        graph["src"].to(device),
        graph["dst"].to(device),
        graph["edge_relation"].to(device),
        graph["edge_norm"].to(device),
        graph["forward_count"],
    )
    relation_losses = []
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    for relation_index, relation_name in enumerate(TARGET_RELATIONS):
        positives = train_edges[relation_name]
        candidates = candidate_tails[relation_name]
        if not positives or not candidates:
            continue
        head_ids = torch.tensor(
            [graph["node_map"][head] for head, _ in positives], device=device
        )
        tail_ids = torch.tensor(
            [graph["tail_map"][tail] for _, tail in positives], device=device
        )
        candidate_ids = torch.tensor(
            [graph["tail_map"][tail] for tail in candidates], device=device
        )
        candidate_lookup = graph["tail_candidate_index"][relation_name]
        positive_mask = torch.zeros(
            (len(graph["node_map"]), len(candidates)), dtype=torch.bool, device=device
        )
        positive_columns = torch.tensor([candidate_lookup[tail] for _, tail in positives], device=device)
        positive_mask[head_ids, positive_columns] = True
        allowed_negatives = len(candidates) - positive_mask.sum(dim=1)
        keep = allowed_negatives[head_ids] > 0
        head_ids, tail_ids = head_ids[keep], tail_ids[keep]
        if not len(head_ids):
            continue

        negative_columns = torch.randint(
            len(candidates), (len(head_ids), negatives), device=device, generator=generator
        )
        invalid = positive_mask[head_ids.unsqueeze(1), negative_columns]
        attempts = 0
        while invalid.any():
            negative_columns[invalid] = torch.randint(
                len(candidates), (int(invalid.sum().item()),), device=device, generator=generator
            )
            invalid = positive_mask[head_ids.unsqueeze(1), negative_columns]
            attempts += 1
            if attempts > 100:
                raise RuntimeError(f"Negative sampling failed for {relation_name}")
        negative_tail_ids = candidate_ids[negative_columns]

        positive_score = model.score_pairs(
            encoded[head_ids], relation_index, model.tail_embedding[tail_ids]
        )
        expanded_heads = encoded[head_ids].unsqueeze(1).expand(-1, negatives, -1).reshape(-1, 128)
        negative_score = model.score_pairs(
            expanded_heads, relation_index, model.tail_embedding[negative_tail_ids.reshape(-1)]
        ).reshape(-1, negatives)
        relation_losses.append(F.softplus(negative_score - positive_score.unsqueeze(1)).mean())

    if not relation_losses:
        raise ValueError("No relation had trainable positives and candidates")
    loss = torch.stack(relation_losses).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.item()


def configure_targets(train_edges, target_edges_by_split, graph):
    candidate_tails = {
        relation: sorted({tail for _, tail in train_edges[relation]})
        for relation in TARGET_RELATIONS
    }
    union_tails = sorted({tail for tails in candidate_tails.values() for tail in tails})
    graph["tail_map"] = {tail: index for index, tail in enumerate(union_tails)}
    graph["tail_candidate_index"] = {
        relation: {tail: index for index, tail in enumerate(candidates)}
        for relation, candidates in candidate_tails.items()
    }
    train_ids = {head for rel in TARGET_RELATIONS for head, _ in train_edges[rel]}
    return candidate_tails, union_tails


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("N", "S", "P", "SP"), required=True)
    parser.add_argument("--size", type=int, choices=(3000, 6000), required=True)
    parser.add_argument("--phase", choices=("select", "final"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--negatives", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-file", type=Path, default=SPLIT_FILE)
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--synthesis-context", action=argparse.BooleanOptionalAction,
                        default=True, help="Include the known training synthesis zone in the message graph.")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    device = torch.device(args.device)

    split_rows = read_csv(args.split_file)
    if args.phase == "select":
        train_column = "train_3000" if args.size == 3000 else "train_6000_fit"
        validation_column = "validation_600"
        test_column = "test_1160"
        max_epochs = args.max_epochs
    else:
        train_column = "train_3000" if args.size == 3000 else "train_6000"
        validation_column = None
        test_column = "test_1160"
        max_epochs = args.epochs or 30
    train_heads = selected_mofs(split_rows, train_column)
    validation_heads = (
        selected_mofs(split_rows, validation_column) if validation_column else set()
    )
    test_heads = selected_mofs(split_rows, test_column)
    if train_heads & (validation_heads | test_heads) or validation_heads & test_heads:
        raise ValueError("Train, validation, and test MOFs must be disjoint")
    input_mofs = train_heads | validation_heads | test_heads
    if args.phase == "select" and args.size == 6000:
        assert len(train_heads) == 5400 and len(validation_heads) == 600
    if args.phase == "select" and args.size == 3000:
        assert len(train_heads) == 3000 and len(validation_heads) == 600

    fused_nodes = {row["id"]: row for row in read_csv(GRAPH / "nodes.csv")}
    structure_nodes = {
        row["id"]: {
            "id": row["id"], "type": row["type"], "label": row["id"],
            "properties": row["structural_feature"], "source": "uniform ASE CIF",
        }
        for row in read_csv(GRAPH / "structure_input_nodes.csv")
    }
    node_properties = dict(fused_nodes)
    node_properties.update(structure_nodes)
    target_edges = read_triples(GRAPH / "triples.tsv")
    split_targets = select_target_edges(
        target_edges, train_heads, validation_heads, test_heads
    )
    train_edges = {
        relation: split_targets[relation]["train"] for relation in TARGET_RELATIONS
    }
    validation_edges = {
        relation: split_targets[relation]["validation"] for relation in TARGET_RELATIONS
    }
    test_edges = {
        relation: split_targets[relation]["test"] for relation in TARGET_RELATIONS
    }

    publication_edges = [
        edge for edge in target_edges
        if edge[1] in MODES["P"]
    ]
    structure_edges = read_triples(GRAPH / "structure_input_edges.tsv")
    synthesis_context = (
        select_synthesis_context(target_edges, train_heads) if args.synthesis_context else set()
    )
    graph = build_graph(
        args.mode, split_rows, input_mofs, publication_edges, structure_edges, node_properties,
        synthesis_context,
    )
    candidate_tails, all_tails = configure_targets(train_edges, split_targets, graph)
    graph["candidate_tail_ids"] = {
        relation: [graph["tail_map"][tail] for tail in candidate_tails[relation]]
        for relation in TARGET_RELATIONS
    }
    if any(not candidate_tails[relation] and train_edges[relation] for relation in TARGET_RELATIONS):
        raise ValueError("A target relation has positives but no train candidates")

    graph_summary = {
        "mofs": len(input_mofs),
        "train_mofs": len(train_heads),
        "validation_mofs": len(validation_heads),
        "test_mofs": len(test_heads),
        "mofs_with_synthesis_context": graph["synthesis_mof_count"],
        "edges_by_relation": graph["input_counts"],
    }
    for key in ("node_type_ids", "src", "dst", "edge_relation", "edge_norm", "synthesis_owner"):
        graph[key] = graph[key].to(device)
    query_groups = (
        training_queries(train_heads, train_edges, args.seed) if args.synthesis_context
        else [(set(), train_edges)]
    )
    layer_count = 3 if args.synthesis_context else 2
    model = CompGCN(
        node_count=len(graph["node_map"]),
        type_count=graph["type_count"],
        relation_count=graph["relation_count"],
        forward_count=graph["forward_count"],
        identity_mask=graph["identity_mask"],
        layer_count=layer_count,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    train_known = None
    output = RUNS
    output.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.run_tag}" if args.run_tag else ""
    run_name = f"{args.mode}_{args.size}{tag}_{args.phase}_seed{args.seed}"
    log_path = output / f"{run_name}.jsonl"
    log_file = log_path.open("w", encoding="utf-8")
    best_mrr, best_epoch, stale = -1.0, 0, 0
    started = time.time()
    print(json.dumps({
        "run": run_name, "device": str(device), "input_mofs": len(input_mofs),
        "train_mofs": len(train_heads), "validation_mofs": len(validation_heads),
        "test_mofs": len(test_heads), "input_edges": len(graph["src"]) // 2,
        "target_train_edges": sum(len(v) for v in train_edges.values()),
        "nodes": len(graph["node_map"]), "relations": graph["relations"],
        "target_tails": {r: len(candidate_tails[r]) for r in TARGET_RELATIONS},
        "input_graph": graph_summary,
        "layers": layer_count, "training_query_groups": len(query_groups),
    }), flush=True)

    best_path = output / f"{run_name}.best.pt"
    for epoch in range(1, max_epochs + 1):
        query_heads, query_edges = query_groups[(epoch - 1) % len(query_groups)]
        training_graph = mask_query_synthesis(graph, query_heads) if query_heads else graph
        loss = train_epoch(
            model, training_graph, query_edges, candidate_tails, train_known, optimizer,
            device, args.negatives, args.seed + epoch,
        )
        if args.phase == "select":
            validation_mrr, validation_metrics = metric_for_split(
                model, graph, validation_edges, candidate_tails, split_targets, device
            )
            metrics = validation_metrics
            score = validation_mrr
        else:
            metrics = {}
            score = 0.0
        row = {
            "epoch": epoch, "loss": loss,
            "validation_macro_mrr": score if args.phase == "select" else None,
            "test_macro_mrr": None,
            "metrics": metrics, "elapsed_seconds": round(time.time() - started, 2),
        }
        log_file.write(json.dumps(row) + "\n")
        log_file.flush()
        progress = {
            "run": run_name, "epoch": epoch, "loss": round(loss, 5),
            "phase": args.phase,
        }
        if args.phase == "select":
            progress["validation_macro_mrr"] = round(score, 5)
        print(json.dumps(progress), flush=True)
        if args.phase == "select":
            if score > best_mrr:
                best_mrr, best_epoch, stale = score, epoch, 0
                torch.save({
                    "state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_validation_macro_mrr": best_mrr,
                    "config": vars(args),
                }, best_path)
            else:
                stale += 1
                if stale >= args.patience:
                    break
    if args.phase == "final":
        test_mrr, test_metrics = metric_for_split(
            model, graph, test_edges, candidate_tails, split_targets, device
        )
        result_path = output / f"{run_name}.test.json"
        result_path.write_text(json.dumps({
            "test_macro_mrr": test_mrr,
            "metrics": test_metrics,
            "epochs": max_epochs,
            "mode": args.mode,
            "size": args.size,
            "input_graph": graph_summary,
            "layers": layer_count,
        }, indent=2) + "\n", encoding="utf-8")
        torch.save({
            "state_dict": model.state_dict(),
            "config": vars(args),
            "input_relations": graph["relations"],
            "input_graph": graph_summary,
            "layers": layer_count,
            "target_relations": TARGET_RELATIONS,
            "mof_ids": sorted(input_mofs),
            "tail_entities": all_tails,
            "node_ids": list(graph["node_map"]),
        }, output / f"{run_name}.pt")
    log_file.close()
    if args.phase == "select":
        best_summary = {
            "best_epoch": best_epoch,
            "best_validation_macro_mrr": best_mrr,
            "run_name": run_name,
        }
        (output / f"{run_name}.json").write_text(
            json.dumps(best_summary, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps({"completed": run_name, "seconds": round(time.time() - started, 2)}), flush=True)


if __name__ == "__main__":
    main()
