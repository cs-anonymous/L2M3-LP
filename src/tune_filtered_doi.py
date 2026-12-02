"""Validation-only hyperparameter search on the MOF6000 DOI split, then one final refit."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import torch

from benchmark_filtered_doi import (
    FILTERED_GRAPH, RESULT_DIR, METRICS, evaluate_gnn, fit_gnn, load_split,
)
from train_compgcn_pytorch import MODES, TARGET_RELATIONS, read_triples, select_synthesis_context
from train_kge import (
    ComplEx, ConvE, TrainingTriples, evaluate, evaluation_labels, train_epoch,
)


OUTPUT = RESULT_DIR / "tuned"
GNN = {"rgcn", "compgcn"}


def configurations(model):
    if model in GNN:
        return [
            dict(layers=3, width=128, dropout=0.2, identity_std=0., lr=.001, epochs=240),
            dict(layers=1, width=64, dropout=.05, identity_std=.12, lr=.004, epochs=360),
            dict(layers=2, width=64, dropout=.1, identity_std=.12, lr=.003, epochs=360),
        ]
    # Weight multiplies the original synthesis-to-context loss ratio.
    if model == "complex":
        return [
            dict(width=128, lr=.003, batch=4096, weight=1., epochs=24),
            dict(width=32, lr=.002, batch=2048, weight=.25, epochs=64),
            dict(width=64, lr=.001, batch=4096, weight=.125, epochs=64),
            dict(width=32, lr=.003, batch=4096, weight=1., epochs=64),
        ]
    return [
        dict(dropout=(.2,.2,.3), lr=.003, batch=4096, weight=1., epochs=56),
        dict(dropout=(.1,.1,.2), lr=.0015, batch=2048, weight=.25, epochs=64),
        dict(dropout=(.3,.3,.45), lr=.002, batch=4096, weight=.125, epochs=64),
        dict(dropout=(.2,.2,.3), lr=.001, batch=4096, weight=.5, epochs=64),
    ]


def macro(relations):
    return {key: mean(row[key] for row in relations.values()) for key in METRICS}


def fit(args, config, epochs, known, input_mofs, rows, context, triples, assessment, selecting):
    device = torch.device(args.device)
    heads, labels = assessment
    trace = []
    original_epochs = {"rgcn":55, "compgcn":48, "conve":30, "complex":2}
    interval = 10 if args.model in GNN else 2

    def scheduled(epoch):
        return epoch in {1, epochs, original_epochs[args.model]} or epoch % interval == 0

    def record(epoch, summary):
        item = {"epoch":epoch, **macro(summary["relations"])}
        trace.append(item)
        print(json.dumps(item), flush=True)

    args.lr = config["lr"]
    torch.manual_seed(args.seed)
    if args.model in GNN:
        def observe(epoch, model, graph, candidates):
            if scheduled(epoch):
                record(epoch, evaluate_gnn(model, graph, candidates, heads, labels, device))

        options = dict(layer_count=config["layers"], width=config["width"], dropout=config["dropout"])
        model, graph, candidates, all_tails, _, _ = fit_gnn(
            args, rows, context, triples, known, input_mofs, epochs,
            encoder_options=options, identity_std=config["identity_std"],
            observe=observe if selecting else None,
        )
        if selecting:
            return trace
        summary = evaluate_gnn(model, graph, candidates, heads, labels, device)
        metadata = {"entities":list(graph["node_map"]), "tail_entities":all_tails, "relations":graph["relations"]}
    else:
        data = TrainingTriples(context, select_synthesis_context(triples, known), device)
        for relation in TARGET_RELATIONS:
            data.loss_weights[data.relation_index[relation]] *= config["weight"]
        sizes = len(data.entities), len(data.relations)
        if args.model == "conve":
            model = ConvE(*sizes)
            model.input_dropout.p, model.feature_dropout.p, model.hidden_dropout.p = config["dropout"]
        else:
            model = ComplEx(*sizes, width=config["width"])
        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
        for epoch in range(1, epochs + 1):
            loss = train_epoch(model, data, optimizer, config["batch"], args.negatives)
            if not isfinite(loss):
                raise ValueError(f"Non-finite loss at epoch {epoch}")
            if selecting and scheduled(epoch):
                record(epoch, evaluate(model, data, heads, labels, device))
        if selecting:
            return trace
        summary = evaluate(model, data, heads, labels, device)
        metadata = {"entities":data.entities, "relations":data.relations}
    torch.save({"model":args.model, "seed":args.seed, "config":config, "epochs":epochs,
                "state_dict":model.state_dict(), **metadata}, args.output / f"{args.model}.pt")
    return summary["relations"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("rgcn","compgcn","complex","conve"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--trial", type=int, help="Run one validation trial; omit to refit the validation winner")
    args = parser.parse_args()
    args.graph_dir, args.seed, args.negatives = FILTERED_GRAPH, 42, 16
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rows, fitting, validation, train, test = load_split()
    triples = read_triples(FILTERED_GRAPH / "triples.tsv")
    context = {edge for edge in triples if edge[1] in MODES["SP"]}
    configs = configurations(args.model)

    def trial_file(index):
        return args.output / f"{args.model}_trial{index}.json"

    if args.trial is not None:
        config = configs[args.trial]
        trace = fit(args, config, config["epochs"], fitting, train | test, rows, context, triples,
                    (validation, evaluation_labels(triples, validation)), selecting=True)
        result = {"config":config, "validation":trace}
        path = trial_file(args.trial)
    else:
        # Highest validation macro Hits@1, then MRR, then first trial and earliest epoch.
        trials = [json.loads(trial_file(i).read_text()) for i in range(len(configs))]
        candidates = [(i, row) for i, trial in enumerate(trials) for row in trial["validation"]]
        index, winner = max(candidates, key=lambda pair: (pair[1]["hits_at_1"],pair[1]["mrr"]))
        config = trials[index]["config"]
        relations = fit(args, config, winner["epoch"], train, train | test, rows, context, triples,
                        (test, evaluation_labels(triples, test)), selecting=False)
        observed = sum(row["positive_edges"] for row in relations.values())
        covered = sum(row["edges"] for row in relations.values())
        hits = sum(round(row["hits_at_1"] * row["edges"]) for row in relations.values())
        result = {"model":args.model, "seed":args.seed, "winner_trial":index, "config":config,
                  "validation":winner, "macro":macro(relations), "test_edges":observed, "covered":covered,
                  "all_test_hits_at_1":hits/observed, "relations":relations}
        path = args.output / f"{args.model}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(path)


if __name__ == "__main__":
    main()
