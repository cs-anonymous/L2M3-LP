"""One-layer relational GCN on the observed MOF neighborhoods with a ComplEx decoder."""
import argparse
import json
from collections import defaultdict
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_link_prediction import summarize
from benchmark_filtered_doi import FILTERED_GRAPH, RESULT_DIR, load_split
from train_compgcn_pytorch import MODES, TARGET_RELATIONS, read_triples
from train_kge import evaluation_labels

OUTPUT = RESULT_DIR / "mrr_search"


class Neighborhoods:
    """Padded one-hop neighbors for batched incoming messages on inverse context edges."""
    def __init__(self, triples, heads, device, inputs="all", idf_power=0., publication_scale=1.):
        head_index = {h: i for i, h in enumerate(heads)}
        edges = defaultdict(lambda: defaultdict(list))
        relations = {"all": MODES["SP"], "structure": MODES["S"], "kernels": {"hasKernel"}}[inputs]
        for h, r, t in triples:
            if h in head_index and r in relations:
                edges[r][head_index[h]].append(t)
        self.relations = sorted(edges)
        self.scales = [publication_scale if r in MODES["P"] else 1. for r in self.relations]
        self.tables, self.sizes, self.edge_weights = [], [], []
        for r in self.relations:
            ids = {t: i + 1 for i, t in enumerate(sorted({t for ts in edges[r].values() for t in ts}))}
            width = max(map(len, edges[r].values()))
            neighbors = np.zeros((len(heads), width), dtype=np.int64)
            for h, ts in edges[r].items():
                neighbors[h, :len(ts)] = [ids[t] for t in sorted(ts)]
            self.tables.append(torch.from_numpy(neighbors).to(device))
            self.sizes.append(len(ids) + 1)
            df = np.bincount(neighbors.ravel(), minlength=len(ids) + 1)
            weights = np.power(1 + np.log((1 + len(heads)) / (1 + df[1:])), idf_power)
            self.edge_weights.append(torch.tensor(np.r_[0., weights], dtype=torch.float32, device=device))


class OneHopRGCN(nn.Module):
    def __init__(self, graph, candidates, width, dropout, normalization):
        super().__init__()
        self.normalization = normalization
        self.dropout = nn.Dropout(dropout)
        self.features = nn.ModuleList(nn.Embedding(n, width, padding_idx=0) for n in graph.sizes)
        self.weights = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in graph.sizes)
        self.self_message = nn.Parameter(torch.zeros(width))
        self.norm = nn.LayerNorm(width)
        self.rel = nn.Parameter(torch.empty(len(TARGET_RELATIONS), width))
        tails = sorted({t for values in candidates.values() for t in values})
        index = {t: i for i, t in enumerate(tails)}
        self.tail = nn.Embedding(len(tails), width)
        self.bias = nn.ParameterList(nn.Parameter(torch.zeros(len(candidates[r]))) for r in TARGET_RELATIONS)
        nn.init.normal_(self.rel, std=.2)
        nn.init.normal_(self.tail.weight, std=.05)
        for i,r in enumerate(TARGET_RELATIONS):
            self.register_buffer(f"tail_ids_{i}", torch.tensor([index[t] for t in candidates[r]]))

    def forward(self, graph, indices):
        message = self.self_message
        for table, features, projection, weight, gain in zip(
                graph.tables, self.features, self.weights, graph.edge_weights, graph.scales):
            ids = table[indices]
            coefficients = weight[ids]
            scale = coefficients.square().sum(dim=1, keepdim=True).clamp_min(1).pow(self.normalization)
            message = message + gain * projection((features(ids) * coefficients.unsqueeze(-1)).sum(dim=1) / scale)
        heads = self.dropout(torch.tanh(self.norm(message)))
        hr, hi = heads.chunk(2, dim=1)
        scores = {}
        for i,r in enumerate(TARGET_RELATIONS):
            rr, ri = self.rel[i].chunk(2)
            query = torch.cat((hr*rr-hi*ri, hr*ri+hi*rr), dim=1)
            scores[r] = query @ self.tail(getattr(self, f"tail_ids_{i}")).T + self.bias[i]
        return scores


def train(args, config, epochs, seed, final=False):
    torch.manual_seed(seed)
    device = torch.device(args.device)
    rows, fitting, validation, train_mofs, test = load_split()
    support = train_mofs if final else fitting
    queries = test if final else validation
    heads = sorted(train_mofs | test)
    lookup = {h:i for i,h in enumerate(heads)}
    train_heads, query_heads = sorted(support), sorted(queries)
    triples = read_triples(FILTERED_GRAPH / "triples.tsv")
    graph = Neighborhoods(triples, heads, device, config.get("inputs", "all"), config.get("idf_power", 0.),
                          config.get("publication_scale", 1.))
    known = evaluation_labels(triples, support)
    candidates = {r: sorted({t for tails in known[r].values() for t in tails}) for r in TARGET_RELATIONS}
    target = {}
    for r in TARGET_RELATIONS:
        cols = {t:i for i,t in enumerate(candidates[r])}
        array = np.zeros((len(train_heads), len(cols)), dtype=np.float32)
        for i,h in enumerate(train_heads):
            for t in known[r].get(h, ()):
                array[i,cols[t]] = 1
        target[r] = torch.from_numpy(array).to(device)
    t_ids = torch.tensor([lookup[h] for h in train_heads], device=device)
    q_ids = torch.tensor([lookup[h] for h in query_heads], device=device)
    model = OneHopRGCN(graph, candidates, config["width"], config["dropout"], config["norm"]).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=.01)
    truth = evaluation_labels(triples, queries)
    trace = []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(t_ids), device=device).split(config["batch"]):
            scores = model(graph, t_ids[batch])
            losses = []
            for r in TARGET_RELATIONS:
                y = target[r][batch]
                # Sum over all observed tails, averaging positive edges within each relation.
                losses.append(-(F.log_softmax(scores[r], dim=1) * y).sum() / y.sum().clamp_min(1))
            loss = torch.stack(losses).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        early_checkpoints = 10 if "inputs" in config else 1
        if epoch == epochs or (not final and (epoch <= early_checkpoints or epoch % 5 == 0)):
            with torch.inference_mode():
                model.eval()
                batches = [model(graph, chunk) for chunk in q_ids.split(128)]
                scores = {r:torch.cat([out[r] for out in batches]).cpu().numpy() for r in TARGET_RELATIONS}
            result = summarize(scores, candidates, query_heads, truth)
            trace.append(dict(epoch=epoch, mrr=result["macro_mrr"],
                              hits1=mean(v["hits_at_1"] for v in result["relations"].values())))
            print(trace[-1], flush=True)
    if final:
        for r, metrics in result["relations"].items():
            metrics["positive_edges"] = sum(len(ts) for ts in truth[r].values())
        observed = sum(item["positive_edges"] for item in result["relations"].values())
        covered = sum(item["edges"] for item in result["relations"].values())
        assert 0 < covered <= observed
        torch.save(dict(config=config, epoch=epochs, seed=seed, candidates=candidates, relations=graph.relations,
                        state_dict=model.state_dict()), OUTPUT / f"rgcn_seed{seed}.pt")
        np.savez_compressed(OUTPUT / f"rgcn_seed{seed}_scores.npz", **scores)
        return dict(seed=seed, config=config, epochs=epochs, macro=trace[-1], test_edges=observed,
                    covered=covered, relations=result["relations"])
    return dict(config=config, seed=seed, trace=trace)


CONFIGS = [
    dict(width=128, dropout=.25, norm=1., lr=.003, batch=96),
    dict(width=256, dropout=.4, norm=.5, lr=.002, batch=128),
    dict(width=256, dropout=.15, norm=.5, lr=.001, batch=64),
    dict(width=128, dropout=.4, norm=1., lr=.001, batch=64),
    dict(width=256, dropout=.35, norm=.5, lr=.002, batch=128, inputs="structure", idf_power=.5),
    dict(width=384, dropout=.45, norm=.5, lr=.001, batch=96, inputs="kernels", idf_power=1.),
    dict(width=256, dropout=.65, norm=.5, lr=.0015, batch=64, inputs="kernels", idf_power=.5),
    dict(width=384, dropout=.5, norm=.5, lr=.001, batch=128, inputs="all", idf_power=.5, publication_scale=.08),
    dict(width=512, dropout=.65, norm=.5, lr=.0008, batch=96, inputs="structure", idf_power=.25),
    dict(width=256, dropout=.65, norm=.5, lr=.002, batch=96, inputs="all", idf_power=.3, publication_scale=.15),
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=int, choices=range(len(CONFIGS)))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.trial is not None:
        result = train(args, CONFIGS[args.trial], 100 if args.trial < 7 else 50, args.seed)
        path = OUTPUT / f"rgcn_trial{args.trial}.json"
    else:
        trials = [json.loads((OUTPUT / f"rgcn_trial{i}.json").read_text()) for i in range(len(CONFIGS))]
        config, winner = max(((t["config"],row) for t in trials for row in t["trace"]),
                             key=lambda pair:pair[1]["mrr"])
        result = train(args, config, winner["epoch"], args.seed, final=True)
        result["selected_validation"] = winner
        path = OUTPUT / f"rgcn_seed{args.seed}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
