"""Train and evaluate link predictors on the filtered fusion graph and fixed DOI split."""

import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import mean

import torch

from audit_link_prediction import summarize
from project_paths import DOI_GROUPED_SPLIT, OUTPUT, RESULTS
from rgcn import RGCN
from train_compgcn_pytorch import (
    MODES, TARGET_RELATIONS, CompGCN, build_graph, configure_targets, mask_query_synthesis,
    read_csv, read_triples, select_synthesis_context, selected_mofs, train_epoch, training_queries,
)
from train_kge import evaluate, evaluation_labels, fit_model


FILTERED_GRAPH = OUTPUT / "data_audit" / "graph_7160_filtered"
RESULT_DIR = RESULTS / "benchmark" / "doi_filtered"
METRICS = ("hits_at_1", "hits_at_3", "hits_at_10", "mrr")
GRAPH_TENSORS = ("node_type_ids", "src", "dst", "edge_relation", "edge_norm")


def load_split():
    rows = read_csv(DOI_GROUPED_SPLIT)
    fit = selected_mofs(rows, "train_6000_fit")
    validation = selected_mofs(rows, "validation_600")
    train = selected_mofs(rows, "train_6000")
    test = selected_mofs(rows, "test_1160")
    doi_by_mof = {row["mof_id"]: row["doi"].strip().lower() for row in rows}
    groups = [{doi_by_mof[mof] for mof in group} for group in (fit, validation, test)]
    if (
        (len(fit), len(validation), len(train), len(test)) != (5400, 600, 6000, 1160)
        or fit | validation != train
        or train | test != doi_by_mof.keys()
        or any(not group or "" in group for group in groups)
        or any(a & b for a, b in combinations(groups, 2))
    ):
        raise ValueError("Expected DOI-disjoint fitting, validation and test splits")
    return rows, fit, validation, train, test


def run_kge(args, context, triples, fit, validation, train, test):
    fit_synthesis = select_synthesis_context(triples, fit)
    _, _, best_epoch, best_mrr = fit_model(
        args, context, fit_synthesis, args.max_epochs,
        (validation, evaluation_labels(triples, validation)),
    )
    full_synthesis = select_synthesis_context(triples, train)
    model, data, _, _ = fit_model(args, context, full_synthesis, best_epoch)
    test_metrics = evaluate(
        model, data, test, evaluation_labels(triples, test), torch.device(args.device),
    )
    checkpoint = {
        "state_dict": model.state_dict(), "entities": data.entities, "relations": data.relations,
    }
    return best_epoch, best_mrr, test_metrics["relations"], checkpoint


@torch.inference_mode()
def evaluate_gnn(model, graph, candidates, heads, labels, device):
    model.eval()
    heads = sorted(heads)
    head_indices = torch.tensor([graph["node_map"][head] for head in heads], device=device)
    encoded = model.encode(*(graph[key] for key in GRAPH_TENSORS), graph["forward_count"])[head_indices]
    scores = {}
    for index, relation in enumerate(TARGET_RELATIONS):
        tail_indices = torch.tensor([graph["tail_map"][tail] for tail in candidates[relation]], device=device)
        scores[relation] = model.score_all(encoded, index, tail_indices).cpu().numpy()
    summary = summarize(scores, candidates, heads, labels)
    for relation, result in summary["relations"].items():
        result["positive_edges"] = sum(len(tails) for tails in labels[relation].values())
        result["coverage"] = result["edges"] / result["positive_edges"]
    return summary


def fit_gnn(args, rows, context, triples, known_mofs, input_mofs, epochs, validation=None,
            encoder_options=None, identity_std=0.0, observe=None):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    node_properties = {row["id"]: row for row in read_csv(args.graph_dir / "nodes.csv")}
    publication = [edge for edge in context if edge[1] in MODES["P"]]
    structure = [edge for edge in context if edge[1] in MODES["S"]]
    synthesis = select_synthesis_context(triples, known_mofs)
    graph = build_graph("SP", rows, input_mofs, publication, structure, node_properties, synthesis)
    if len(graph["src"]) != 2 * (len(context) + len(synthesis)):
        raise ValueError("Message graph does not match the configured structure, publication and training edges")
    train_edges = {relation: [] for relation in TARGET_RELATIONS}
    for head, relation, tail in sorted(synthesis):
        train_edges[relation].append((head, tail))
    candidates, all_tails = configure_targets(train_edges, None, graph)
    for key in (*GRAPH_TENSORS, "synthesis_owner"):
        graph[key] = graph[key].to(device)
    model_options = dict(
        node_count=len(graph["node_map"]), type_count=graph["type_count"],
        relation_count=graph["relation_count"], identity_mask=graph["identity_mask"], layer_count=3,
    )
    model_options.update(encoder_options or {})
    if args.model == "compgcn":
        model = CompGCN(**model_options, forward_count=graph["forward_count"]).to(device)
    else:
        model = RGCN(**model_options).to(device)
    if identity_std:
        torch.nn.init.normal_(model.node_identity.weight, std=identity_std)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    query_groups = [
        (mask_query_synthesis(graph, heads), edges)
        for heads, edges in training_queries(known_mofs, train_edges, args.seed)
    ]
    phase = "select" if validation or observe is not None else "final"
    best_epoch, best_mrr = 0, -1.0
    for epoch in range(1, epochs + 1):
        message_graph, query_edges = query_groups[(epoch - 1) % len(query_groups)]
        loss = train_epoch(model, message_graph, query_edges, candidates, None, optimizer,
                           device, args.negatives, args.seed + epoch)
        if not isfinite(loss):
            raise RuntimeError(f"Non-finite loss in {args.model} {phase}, epoch {epoch}")
        if observe is not None:
            observe(epoch, model, graph, candidates)
        progress = {"model": args.model, "phase": phase, "epoch": epoch, "loss": round(loss, 6)}
        if validation:
            summary = evaluate_gnn(model, graph, candidates, *validation, device)
            mrr = summary["macro_mrr"]
            progress["validation_macro_mrr"] = round(mrr, 6)
            if mrr > best_mrr:
                best_epoch, best_mrr = epoch, mrr
        print(json.dumps(progress), flush=True)
        if validation and epoch - best_epoch >= args.patience:
            break
    return model, graph, candidates, all_tails, best_epoch, best_mrr


def run_gnn(args, rows, context, triples, fit, validation, train, test):
    input_mofs = train | test
    _, _, _, _, best_epoch, best_mrr = fit_gnn(
        args, rows, context, triples, fit, input_mofs, args.max_epochs,
        (validation, evaluation_labels(triples, validation)),
    )
    model, graph, candidates, all_tails, _, _ = fit_gnn(
        args, rows, context, triples, train, input_mofs, best_epoch,
    )
    test_metrics = evaluate_gnn(
        model, graph, candidates, test, evaluation_labels(triples, test), torch.device(args.device),
    )
    checkpoint = {
        "state_dict": model.state_dict(), "entities": list(graph["node_map"]),
        "relations": graph["relations"], "tail_entities": all_tails, "layers": 3,
    }
    return best_epoch, best_mrr, test_metrics["relations"], checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("rgcn", "compgcn", "conve", "complex"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--graph-dir", type=Path, default=FILTERED_GRAPH)
    parser.add_argument("--output", type=Path, default=RESULT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--negatives", type=int, default=16)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--export-test", action="store_true", help="Export the DOI test targets and exit.")
    args = parser.parse_args()
    if not args.model and not args.export_test:
        parser.error("Use --model or --export-test")

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    gnn = args.model in {"rgcn", "compgcn"}
    args.max_epochs = args.max_epochs if args.max_epochs is not None else (60 if gnn else 48)
    args.patience = args.patience if args.patience is not None else (8 if gnn else 12)
    args.lr = args.lr if args.lr is not None else (0.001 if gnn else 0.003)
    if min(args.max_epochs, args.patience, args.negatives) < 1 or args.batch_size < 2 or args.lr <= 0:
        parser.error("Use positive training settings and a batch size of at least two")

    rows, fit, validation, train, test = load_split()
    triples = read_triples(args.graph_dir / "triples.tsv")
    context = {edge for edge in triples if edge[1] in MODES["SP"]}
    test_edges = select_synthesis_context(triples, test)
    training_edges = select_synthesis_context(triples, train)
    if len(context) + len(test_edges) + len(training_edges) != len(triples):
        raise ValueError("Graph contains duplicates, unknown relations, or unassigned synthesis links")
    if args.export_test or args.model == "complex":
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "test_synthesis.tsv").open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(sorted(test_edges))
        if args.export_test:
            return
    if gnn:
        best_epoch, best_mrr, relations, checkpoint = run_gnn(
            args, rows, context, triples, fit, validation, train, test,
        )
    else:
        best_epoch, best_mrr, relations, checkpoint = run_kge(
            args, context, triples, fit, validation, train, test,
        )
    observed = len(test_edges)
    covered = sum(row["edges"] for row in relations.values())
    macro = {metric: mean(row[metric] for row in relations.values()) for metric in METRICS}
    hits1 = sum(round(row["hits_at_1"] * row["edges"]) for row in relations.values())
    result = {
        "model": args.model, "seed": args.seed, "graph_dir": str(args.graph_dir),
        "best_epoch": best_epoch, "validation_macro_mrr": best_mrr,
        "train_mofs": len(train), "test_mofs": len(test),
        "train_dois": len({row["doi"].strip().lower() for row in rows if row["mof_id"] in train}),
        "test_dois": len({row["doi"].strip().lower() for row in rows if row["mof_id"] in test}),
        "context_edges_by_relation": dict(sorted(Counter(edge[1] for edge in context).items())),
        "train_synthesis_edges": len(training_edges), "test_synthesis_edges": observed,
        "covered_test_synthesis_edges": covered,
        "macro": macro, "micro_hits_at_1": hits1 / covered,
        "micro_hits_at_1_all_test_edges": hits1 / observed,
        "relations": relations,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({"config": vars(args), **checkpoint}, args.output / f"{args.model}.pt")
    (args.output / f"{args.model}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"model": args.model, "test_macro": macro, "best_epoch": best_epoch}), flush=True)


if __name__ == "__main__":
    main()
