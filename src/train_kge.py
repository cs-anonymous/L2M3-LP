"""Compare standalone ComplEx and ConvE on the withheld MOF synthesis zones."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_link_prediction import summarize
from project_paths import GRAPH, PAPER_OVERLAP_SPLIT, RUNS
from train_compgcn_pytorch import (
    MODES, TARGET_RELATIONS, read_csv, read_triples, select_input_edges,
    select_synthesis_context, selected_mofs,
)


EMBEDDING_DIM = 128
MODELS = ("complex", "conve")


class EmbeddingModel(nn.Module):
    def __init__(self, entity_count, relation_count, width=EMBEDDING_DIM):
        super().__init__()
        self.entities = nn.Embedding(entity_count, width)
        self.relations = nn.Embedding(relation_count, width)
        nn.init.normal_(self.entities.weight, std=0.1)
        nn.init.normal_(self.relations.weight, std=0.1)

    def score_samples(self, heads, relations, tails):
        query = self.encode_query(heads, relations)
        return torch.bmm(self.entities(tails), query.unsqueeze(-1)).squeeze(-1)

    def score_all(self, heads, relations, tails):
        return self.encode_query(heads, relations) @ self.entities(tails).T


class ComplEx(EmbeddingModel):
    def encode_query(self, heads, relations):
        hr, hi = self.entities(heads).chunk(2, dim=1)
        rr, ri = self.relations(relations).chunk(2, dim=1)
        return torch.cat((hr * rr - hi * ri, hr * ri + hi * rr), dim=1)


class ConvE(EmbeddingModel):
    def __init__(self, entity_count, relation_count):
        super().__init__(entity_count, relation_count)
        channels = 16
        self.input_norm = nn.BatchNorm2d(1)
        self.input_dropout = nn.Dropout(0.2)
        self.convolution = nn.Conv2d(1, channels, kernel_size=3, bias=False)
        self.feature_norm = nn.BatchNorm2d(channels)
        self.feature_dropout = nn.Dropout2d(0.2)
        self.projection = nn.Linear(channels * 14 * 14, EMBEDDING_DIM)
        self.hidden_norm = nn.BatchNorm1d(EMBEDDING_DIM)
        self.hidden_dropout = nn.Dropout(0.3)
        self.tail_bias = nn.Parameter(torch.zeros(entity_count))

    def encode_query(self, heads, relations):
        stacked = torch.cat((self.entities(heads), self.relations(relations)), dim=1)
        inputs = stacked.reshape(-1, 1, 16, 16)
        features = self.convolution(self.input_dropout(self.input_norm(inputs)))
        features = self.feature_dropout(F.relu(self.feature_norm(features)))
        hidden = self.hidden_dropout(self.projection(features.flatten(1)))
        return F.relu(self.hidden_norm(hidden))

    def score_samples(self, heads, relations, tails):
        return super().score_samples(heads, relations, tails) + self.tail_bias[tails]

    def score_all(self, heads, relations, tails):
        return super().score_all(heads, relations, tails) + self.tail_bias[tails]


def create_model(kind, entity_count, relation_count):
    model_class = {"complex": ComplEx, "conve": ConvE}[kind]
    return model_class(entity_count, relation_count)


def load_experiment(split_file):
    rows = read_csv(split_file)
    train = selected_mofs(rows, "train_6000")
    fit = selected_mofs(rows, "train_6000_fit")
    validation = selected_mofs(rows, "validation_600")
    test = selected_mofs(rows, "test_1160")
    mofs = train | test
    if (len(train), len(fit), len(validation), len(test), len(mofs)) != (6000, 5400, 600, 1160, 7160):
        raise ValueError("Expected the MOF6000 evaluation split")
    if fit & validation or fit | validation != train:
        raise ValueError("The fitting and validation MOFs must partition the training MOFs")
    triples = read_triples(GRAPH / "triples.tsv")
    publication = [edge for edge in triples if edge[1] in MODES["P"]]
    structure = read_triples(GRAPH / "structure_input_edges.tsv")
    context = select_input_edges("SP", mofs, publication, structure)
    for relation in ("hasPaper", "hasKernel"):
        if {head for head, r, _ in context if r == relation and head in mofs} != mofs:
            raise ValueError(f"Incomplete {relation} context for MOF6000")
    return context, triples, fit, validation, train, test


class TrainingTriples:
    def __init__(self, context, synthesis, device):
        triples = sorted(context | synthesis)
        self.entities = sorted({node for head, _, tail in triples for node in (head, tail)})
        self.relations = sorted({relation for _, relation, _ in triples})
        self.entity_index = {node: index for index, node in enumerate(self.entities)}
        self.relation_index = {relation: index for index, relation in enumerate(self.relations)}
        self.edges = torch.tensor([
            (self.entity_index[head], self.relation_index[relation], self.entity_index[tail])
            for head, relation, tail in triples
        ], dtype=torch.long, device=device)
        self.known_keys = self.keys(*self.edges.unbind(dim=1)).sort().values

        tails_by_relation = defaultdict(set)
        self.target_candidates = defaultdict(set)
        for _, relation, tail in triples:
            tails_by_relation[relation].add(self.entity_index[tail])
            if relation in TARGET_RELATIONS:
                self.target_candidates[relation].add(tail)
        self.target_candidates = {
            relation: sorted(self.target_candidates[relation]) for relation in TARGET_RELATIONS
        }
        buckets = [sorted(tails_by_relation[relation]) for relation in self.relations]
        self.bucket_tails = torch.tensor([tail for bucket in buckets for tail in bucket], device=device)
        self.bucket_sizes = torch.tensor([len(bucket) for bucket in buckets], device=device)
        self.bucket_offsets = self.bucket_sizes.cumsum(dim=0) - self.bucket_sizes
        self.loss_weights = torch.tensor([
            len(context) / len(synthesis) if relation in TARGET_RELATIONS else 1.0
            for relation in self.relations
        ], device=device)

    def keys(self, heads, relations, tails):
        size = len(self.entities)
        return (relations * size + heads) * size + tails

    def sample_negatives(self, heads, relations, count):
        draws = torch.rand(len(heads), count, device=heads.device)
        slots = (draws * self.bucket_sizes[relations, None]).long()
        tails = self.bucket_tails[slots + self.bucket_offsets[relations, None]]
        keys = self.keys(heads[:, None], relations[:, None], tails).contiguous()
        locations = torch.searchsorted(self.known_keys, keys).clamp_max_(len(self.known_keys) - 1)
        return tails, self.known_keys[locations] != keys


def train_epoch(model, data, optimizer, batch_size, negatives):
    model.train()
    edges = data.edges[torch.randperm(len(data.edges), device=data.edges.device)]
    losses = []
    for batch in edges.split(batch_size):
        if len(batch) == 1:
            # ConvE batch normalization needs a batch of at least two examples.
            batch = torch.cat((batch, edges[:1]))
        heads, relations, positives = batch.unbind(dim=1)
        tails, valid = data.sample_negatives(heads, relations, negatives)
        candidates = torch.cat((positives[:, None], tails), dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=heads.is_cuda):
            scores = model.score_samples(heads, relations, candidates)
        differences = scores[:, 1:].float() - scores[:, :1].float()
        weights = data.loss_weights[relations, None] * valid
        loss = (F.softplus(differences) * weights).sum() / weights.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()


def evaluation_labels(triples, heads):
    labels = defaultdict(lambda: defaultdict(set))
    for head, relation, tail in triples:
        if head in heads and relation in TARGET_RELATIONS:
            labels[relation][head].add(tail)
    return labels


@torch.inference_mode()
def score_candidates(model, entity_index, relation_index, heads, candidates, device):
    model.eval()
    head_ids = torch.tensor([entity_index[head] for head in heads], device=device)
    scores = {}
    for relation, tails in candidates.items():
        rel_ids = torch.full_like(head_ids, relation_index[relation])
        tail_ids = torch.tensor([entity_index[tail] for tail in tails], device=device)
        scores[relation] = model.score_all(head_ids, rel_ids, tail_ids).cpu().numpy()
    return scores


def evaluate(model, data, heads, labels, device):
    heads = sorted(heads)
    candidates = data.target_candidates
    scores = score_candidates(model, data.entity_index, data.relation_index, heads, candidates, device)
    metrics = summarize(scores, candidates, heads, labels)
    for relation, result in metrics["relations"].items():
        count = sum(len(tails) for tails in labels[relation].values())
        result["positive_edges"] = count
        result["coverage"] = result["edges"] / max(1, count)
    return metrics


def fit_model(args, context, synthesis, epochs, validation=None):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    data = TrainingTriples(context, synthesis, device)
    model = create_model(args.model, len(data.entities), len(data.relations)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    best_epoch, best_mrr = 0, -1.0
    phase = "select" if validation else "final"
    started = time.monotonic()
    print(json.dumps({
        "model": args.model, "phase": phase, "device": str(device), "seed": args.seed,
        "context_edges": len(context), "synthesis_edges": len(synthesis),
        "synthesis_mofs": len({head for head, _, _ in synthesis}),
        "entities": len(data.entities), "relations": dict(Counter(edge[1] for edge in context | synthesis)),
    }), flush=True)
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, data, optimizer, args.batch_size, args.negatives)
        if not np.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in {args.model} {phase}, epoch {epoch}")
        progress = {
            "phase": phase, "epoch": epoch, "loss": round(loss, 6),
            "seconds": round(time.monotonic() - started, 2),
        }
        if validation:
            metrics = evaluate(model, data, *validation, device)
            mrr = metrics["macro_mrr"]
            progress["validation_macro_mrr"] = round(mrr, 6)
            if mrr > best_mrr:
                best_epoch, best_mrr = epoch, mrr
        print(json.dumps(progress), flush=True)
        if validation and epoch - best_epoch >= args.patience:
            break
    return model, data, best_epoch, best_mrr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--split-file", type=Path, default=PAPER_OVERLAP_SPLIT)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=48)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--negatives", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.003)
    args = parser.parse_args()
    if min(args.max_epochs, args.patience, args.negatives) < 1 or args.batch_size < 2:
        parser.error("Use positive epoch, patience, and negative counts, and a batch size of at least two")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    context, triples, fit, validation, train, test = load_experiment(args.split_file)
    fit_synthesis = select_synthesis_context(triples, fit)
    best_epoch, validation_mrr = fit_model(
        args, context, fit_synthesis, args.max_epochs,
        (validation, evaluation_labels(triples, validation)),
    )[2:]
    full_synthesis = select_synthesis_context(triples, train)
    model, data, _, _ = fit_model(args, context, full_synthesis, best_epoch)
    test_metrics = evaluate(
        model, data, test, evaluation_labels(triples, test), torch.device(args.device),
    )
    result = {
        "model": args.model, "seed": args.seed, "split": str(args.split_file),
        "best_epoch": best_epoch, "validation_macro_mrr": validation_mrr,
        "test_macro_mrr": test_metrics["macro_mrr"], "metrics": test_metrics["relations"],
        "context_edges": len(context), "synthesis_edges": len(full_synthesis),
        "test_mofs": len(test),
    }
    output = RUNS
    output.mkdir(parents=True, exist_ok=True)
    name = output / f"{args.model}_6000_{args.run_tag}_seed{args.seed}"
    torch.save({
        "kind": args.model, "config": vars(args), "state_dict": model.state_dict(),
        "entities": data.entities, "relations": data.relations,
    }, name.with_suffix(".pt"))
    name.with_suffix(".test.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "model": args.model, "best_epoch": best_epoch, "test_macro_mrr": result["test_macro_mrr"],
        "solvent_mrr": result["metrics"]["hasSolvent"]["mrr"],
    }), flush=True)


if __name__ == "__main__":
    main()
