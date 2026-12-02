"""Measure label count and optimizer update count on the fixed DOI validation set."""

import argparse
import json
import random
from collections import defaultdict
from statistics import mean

import torch

from audit_link_prediction import summarize
from benchmark_filtered_doi import FILTERED_GRAPH, RESULT_DIR, fit_gnn, load_split
from train_compgcn_pytorch import (
    MODES,
    TARGET_RELATIONS,
    read_triples,
    select_synthesis_context,
)
from train_kge import evaluation_labels, fit_model, score_candidates


def fit_label_count(args, rows, fitting, validation, triples, context):
    by_doi = defaultdict(set)
    for row in rows:
        if row["mof_id"] in fitting:
            by_doi[row["doi"].strip().lower()].add(row["mof_id"])
    papers = sorted(by_doi)
    random.Random(args.seed).shuffle(papers)

    def select(limit):
        chosen = set()
        for paper in papers:
            chosen.update(by_doi[paper])
            if len(chosen) >= limit:
                return chosen
        raise ValueError(f"Too few fitting MOFs for {limit}")

    heads = sorted(validation)
    selected = select(args.label_count)
    synthesis = select_synthesis_context(triples, selected)
    smallest = select_synthesis_context(triples, select(2000))
    candidates = {
        rel: sorted({t for _, r, t in smallest if r == rel}) for rel in TARGET_RELATIONS
    }
    edge_count = len(context) + len(synthesis)
    args.batch_size = (edge_count + 79) // 80
    assert (edge_count + args.batch_size - 1) // args.batch_size == 80
    model, data, _, _ = fit_model(args, context, synthesis, 20)
    scores = score_candidates(
        model,
        data.entity_index,
        data.relation_index,
        heads,
        candidates,
        torch.device(args.device),
    )
    relations = summarize(
        scores, candidates, heads, evaluation_labels(triples, validation)
    )["relations"]
    return dict(
        mofs=len(selected),
        dois=sum(bool(by_doi[doi] & selected) for doi in papers),
        edges=len(synthesis),
        updates=1600,
        batch_size=args.batch_size,
        covered=sum(v["edges"] for v in relations.values()),
        macro_mrr=mean(v["mrr"] for v in relations.values()),
        macro_hits1=mean(v["hits_at_1"] for v in relations.values()),
    )


def measure_updates(args, rows, fitting, validation, input_mofs, triples, context):
    args.graph_dir, args.patience = FILTERED_GRAPH, 240
    trace = []
    device = torch.device(args.device)
    labels = evaluation_labels(triples, validation)

    from benchmark_filtered_doi import evaluate_gnn

    def observe(epoch, model, graph, candidates):
        summary = evaluate_gnn(model, graph, candidates, validation, labels, device)
        row = dict(epoch=epoch, validation_macro_mrr=summary["macro_mrr"])
        print(json.dumps(row), flush=True)
        trace.append(row)

    fit_gnn(args, rows, context, triples, fitting, input_mofs, 240, observe=observe)
    first, full = (
        max(trace[:upper], key=lambda row: row["validation_macro_mrr"])
        for upper in (60, 240)
    )
    return dict(first_60_best=first, full_best=full, validation_curve=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--label-count", type=int, choices=(2000, 4000, 5400))
    task.add_argument("--gnn-budget", choices=("rgcn", "compgcn"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.seed, args.negatives = 42, 16
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rows, fitting, validation, train, test = load_split()
    triples = read_triples(FILTERED_GRAPH / "triples.tsv")
    context = {edge for edge in triples if edge[1] in MODES["SP"]}
    if args.label_count:
        args.model, args.lr = "conve", 0.003
        result = fit_label_count(args, rows, fitting, validation, triples, context)
        name = f"validation_size_{args.label_count}.json"
    else:
        args.model, args.lr = args.gnn_budget, 0.001
        result = measure_updates(
            args, rows, fitting, validation, train | test, triples, context
        )
        name = f"validation_budget_{args.gnn_budget}.json"
    (RESULT_DIR / name).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
