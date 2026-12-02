"""Validation-selected structural initialization and supervised training on MOF6000."""

import argparse
import json
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_link_prediction import summarize
from benchmark_filtered_doi import FILTERED_GRAPH, load_split
from mof_structure_spectrum import OUTPUT
from rgcn_mrr import Neighborhoods, OneHopRGCN
from train_compgcn_pytorch import TARGET_RELATIONS, read_triples
from train_kge import evaluation_labels


class StructuralGNN(OneHopRGCN):
    def __init__(self, graph, candidates, width, cfg, comp):
        super().__init__(graph, candidates, width, cfg["drop"], 0.5)
        self.comp = comp
        self.self_projection = nn.Linear(width, width, bias=False)
        if comp:
            self.inverse_weight = nn.Linear(width, width, bias=False)
            self.context_relation = nn.Parameter(torch.ones(len(graph.tables), width))
        self.gain = cfg["gain"]

    def forward(self, graph, x, ids):
        h = self.self_message + self.gain * self.self_projection(x)
        for i, table in enumerate(graph.tables):
            neighbor_ids = table[ids]
            a = graph.edge_weights[i][neighbor_ids]
            a = F.normalize(a, dim=1)
            aggregate = torch.bmm(
                a[:, None, :], self.features[i](neighbor_ids)
            ).squeeze(1)
            if self.comp:
                # Mult composition is linear in the source for each inverse edge type.
                msg = self.inverse_weight(aggregate * self.context_relation[i])
            else:
                msg = self.weights[i](aggregate)
            h = h + graph.scales[i] * msg
        return self.dropout(torch.tanh(self.norm(h)))

    def score(self, h, i):
        hr, hi = h.chunk(2, dim=1)
        rr, ri = self.rel[i].chunk(2)
        query = torch.cat((hr * rr - hi * ri, hr * ri + hi * rr), dim=1)
        return query @ self.tail(getattr(self, f"tail_ids_{i}")).T + self.bias[i]


class SpectralKGE(nn.Module):
    """ComplEx/ConvE with structure-initialized MOF embeddings and trainable candidate embeddings."""

    def __init__(self, z, candidates, cfg, kind):
        super().__init__()
        width = z.shape[1]
        self.kind = kind
        self.heads = nn.Embedding.from_pretrained(z.clone(), freeze=cfg["freeze"])
        self.rel = nn.Embedding(len(TARGET_RELATIONS), width)
        tails = sorted({t for values in candidates.values() for t in values})
        index = {t: i for i, t in enumerate(tails)}
        self.tail = nn.Embedding(len(tails), width)
        self.bias = nn.Parameter(torch.zeros(len(tails)))
        nn.init.normal_(self.tail.weight, std=0.035)
        nn.init.normal_(self.rel.weight, std=0.2)
        self.drop = nn.Dropout(cfg["drop"])
        for i, r in enumerate(TARGET_RELATIONS):
            self.register_buffer(
                f"tail_ids_{i}", torch.tensor([index[t] for t in candidates[r]])
            )
        if kind == "conve":
            self.height = 16
            self.columns = 2 * width // self.height
            channels = 12
            self.conv = nn.Sequential(
                nn.BatchNorm2d(1),
                nn.Dropout(cfg["drop"] / 2),
                nn.Conv2d(1, channels, 3, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(),
                nn.Dropout2d(cfg["drop"] / 2),
                nn.Flatten(),
                nn.Linear(channels * (self.height - 2) * (self.columns - 2), width),
                nn.BatchNorm1d(width),
                nn.Dropout(cfg["drop"]),
                nn.ReLU(),
            )

    def forward(self, graph, x, ids):
        return self.heads(ids)

    def score(self, h, i):
        tail_ids = getattr(self, f"tail_ids_{i}")
        if self.kind == "complex":
            hr, hi = self.drop(h).chunk(2, dim=1)
            rr, ri = self.rel.weight[i].chunk(2)
            query = torch.cat((hr * rr - hi * ri, hr * ri + hi * rr), dim=1)
        else:
            stacked = torch.cat((h, self.rel.weight[i].expand_as(h)), dim=1)
            query = self.conv(stacked.reshape(-1, 1, self.height, self.columns))
        return query @ self.tail(tail_ids).T + self.bias[tail_ids]


def features(heads, cfg, device, triples, output):
    assert heads == (output / "heads.txt").read_text().splitlines()
    width, power = cfg["width"], cfg["power"]
    if power == 0:
        return torch.zeros(len(heads), width, device=device)
    views = [1, 3] if power == "both" else [power]
    parts = []
    for view in views:
        z = torch.from_numpy(
            np.load(output / f"spectrum{view}.npy")[:, : width // len(views)].copy()
        ).to(device)
        # Mild whitening gives less dominant structural components some weight.
        z = z / z.square().mean(0).clamp_min(1e-10).pow(cfg["white"] / 2)
        parts.append(F.normalize(z, dim=1))
    z = F.normalize(torch.cat(parts, dim=1), dim=1)
    mix = cfg.get("paper_mean", 0.0)
    if mix:
        # Use only surviving hasPaper edges. Pool unlabeled structure features, including self.
        groups = {}
        index = {h: i for i, h in enumerate(heads)}
        for h, r, t in triples:
            if r == "hasPaper":
                groups.setdefault(t, []).append(index[h])
        member, group = zip(
            *[(i, j) for j, ids in enumerate(groups.values()) for i in ids]
        )
        member = torch.tensor(member, device=device)
        group = torch.tensor(group, device=device)
        sums = z.new_zeros(len(groups), width).index_add_(0, group, z[member])
        pooled = F.normalize(sums, dim=1)
        z[member] = F.normalize((1 - mix) * z[member] + mix * pooled[group], dim=1)
    return z * np.sqrt(width)


def paper_members(heads, triples, device):
    indices = {h: i for i, h in enumerate(heads)}
    groups = {}
    for h, r, t in triples:
        if r == "hasPaper":
            groups.setdefault(t, []).append(indices[h])
    table = np.full((len(heads), max(map(len, groups.values()))), -1, dtype=np.int64)
    table[:, 0] = np.arange(len(heads))
    for members in groups.values():
        table[np.ix_(members, range(len(members)))] = members
    return torch.from_numpy(table).to(device)


def encode(model, graph, z, ids, members, mix):
    if not mix:
        return model(graph, z[ids], ids)
    group = members[ids]
    unique, inv = group.clamp_min(0).unique(return_inverse=True)
    encoded = model(graph, z[unique], unique)
    local = encoded[torch.searchsorted(unique, ids)]
    mean = (encoded[inv] * (group >= 0).unsqueeze(2)).sum(1) / (group >= 0).sum(
        1, keepdim=True
    )
    return (1 - mix) * local + mix * mean


def ridge_scores(h_train, h_query, target, regularization):
    # Relation-specific linear readout, estimated on available training labels only.
    scores, readout = {}, {}
    for r, y in target.items():
        mask = y.sum(1) > 0
        x = h_train[mask]
        center = x.mean(0)
        x = F.normalize(x - center, dim=1)
        q = F.normalize(h_query - center, dim=1)
        y = y[mask]
        prior = y.mean(0)
        cov = x.T @ x
        cov.diagonal().add_(regularization)
        w = torch.linalg.solve(cov, x.T @ (y - prior))
        scores[r] = (q @ w + prior).cpu().numpy()
        readout[r] = dict(center=center, weight=w, prior=prior)
    return scores, readout


def configs(kind):
    gnn = kind in ("rgcn", "compgcn")
    if gnn:
        base = dict(
            width=512,
            drop=0.65,
            lr=0.0008,
            batch=96,
            power=1,
            white=0.25,
            gain=1.0,
            paper=0.04,
            idf=0.25,
            epochs=24,
        )
        variants = [
            dict(power=0, gain=0.0, paper=0.0),
            {},
            dict(power=3),
            dict(power="both", gain=2.0),
            dict(power=3, white=0.65, gain=2.0),
            dict(width=768, power="both", gain=2.0, drop=0.7, lr=0.0006),
            dict(width=512, power=3, gain=3.0, white=0.35, paper=0.0, drop=0.45),
        ]
        variants.extend(
            [
                dict(power=1, white=0.15, gain=2.0, paper_mean=0.65, drop=0.65),
                dict(
                    width=768,
                    power="both",
                    white=0.25,
                    gain=2.0,
                    paper_mean=0.8,
                    drop=0.65,
                ),
                dict(
                    width=512, power=3, white=0.45, gain=2.0, paper_mean=0.75, lr=0.0006
                ),
                dict(
                    width=512, power=1, gain=1.0, paper=0.0, group_mix=0.65, drop=0.65
                ),
                dict(
                    width=512,
                    power=1,
                    gain=0.5,
                    paper=0.0,
                    group_mix=0.85,
                    drop=0.60,
                    ridge=3.0,
                ),
                dict(
                    width=768,
                    power="both",
                    gain=0.5,
                    paper=0.0,
                    group_mix=0.55,
                    drop=0.65,
                    ridge=1.0,
                ),
                dict(
                    width=768,
                    power=1,
                    white=0.15,
                    gain=0.8,
                    paper=0.0,
                    group_mix=0.55,
                    drop=0.55,
                    ridge=8.0,
                ),
            ]
        )
    else:
        base = dict(
            width=256,
            drop=0.35,
            lr=0.001,
            batch=96,
            power=1,
            white=0.25,
            freeze=True,
            epochs=35,
        )
        if kind == "complex":
            variants = [
                {},
                dict(power=3),
                dict(power="both", width=512),
                dict(width=768, power=3, white=0.5),
                dict(width=512, power="both", freeze=False, drop=0.45),
            ]
        else:
            base.update(width=128, batch=128, drop=0.35)
            variants = [
                {},
                dict(power=3),
                dict(width=256, power="both"),
                dict(width=256, power=3, freeze=False),
                dict(width=256, power=1, white=0.60),
            ]
        variants.extend(
            [
                dict(width=256, power=1, white=0.35, paper_mean=0.6),
                dict(
                    width=512 if kind == "complex" else 256,
                    power="both",
                    white=0.35,
                    paper_mean=0.8,
                    drop=0.35,
                ),
                dict(
                    width=512 if kind == "complex" else 256,
                    power=1,
                    white=0.0,
                    paper_mean=0.35,
                    epochs=72,
                    lr=0.003 if kind == "complex" else 0.0006,
                    drop=0.2,
                ),
                dict(
                    width=384,
                    power=1,
                    white=0.1,
                    paper_mean=0.5,
                    epochs=60,
                    lr=0.002,
                    drop=0.5,
                ),
            ]
        )
    return [base | variant for variant in variants]


def run(
    kind,
    cfg,
    device,
    seed,
    final_epochs=None,
    *,
    triples=None,
    output=OUTPUT,
    training_mofs=None,
    candidates=None,
):
    torch.manual_seed(seed)
    _, fit, valid, train, test = load_split()
    final = final_epochs is not None
    heads = sorted(train | test)
    if training_mofs is not None:
        if not final or not training_mofs or not training_mofs <= train:
            raise ValueError(
                "An explicit training subset requires a final run and training DOI members"
            )
        train = training_mofs
    known = sorted(train if final else fit)
    query = sorted(test if final else valid)
    if triples is None:
        triples = read_triples(FILTERED_GRAPH / "triples.tsv")
    train_truth = evaluation_labels(triples, set(known))
    truth = evaluation_labels(triples, set(query))
    if candidates is None:
        candidates = {
            r: sorted({t for ts in train_truth[r].values() for t in ts})
            for r in TARGET_RELATIONS
        }
    target = {}
    for r in TARGET_RELATIONS:
        cols = {t: i for i, t in enumerate(candidates[r])}
        y = np.zeros((len(known), len(cols)), dtype=np.float32)
        for i, h in enumerate(known):
            for tail in train_truth[r].get(h, ()):
                y[i, cols[tail]] = 1
        target[r] = torch.from_numpy(y).to(device)
    lookup = {h: i for i, h in enumerate(heads)}
    known_ids = torch.tensor([lookup[h] for h in known], device=device)
    query_ids = torch.tensor([lookup[h] for h in query], device=device)
    z = features(heads, cfg, device, triples, output)
    mix = cfg.get("group_mix", 0.0)
    members = paper_members(heads, triples, device) if mix else None
    graph = None
    if kind in ("rgcn", "compgcn"):
        graph = Neighborhoods(
            triples,
            heads,
            device,
            "all" if cfg["paper"] else "structure",
            cfg["idf"],
            cfg["paper"],
        )
        model = StructuralGNN(graph, candidates, cfg["width"], cfg, kind == "compgcn")
    else:
        model = SpectralKGE(z, candidates, cfg, kind)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    trace = []
    epochs = final_epochs or cfg["epochs"]
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(known), device=device).split(cfg["batch"]):
            ids = known_ids[batch]
            h = encode(model, graph, z, ids, members, mix)
            loss = []
            for i, r in enumerate(TARGET_RELATIONS):
                y = target[r][batch]
                loss.append(
                    -(F.log_softmax(model.score(h, i), 1) * y).sum()
                    / y.sum().clamp_min(1)
                )
            opt.zero_grad(set_to_none=True)
            torch.stack(loss).mean().backward()
            opt.step()
        if epoch == epochs or (not final and (epoch <= 12 or epoch % 3 == 0)):
            model.eval()
            scores = {r: [] for r in TARGET_RELATIONS}
            with torch.inference_mode():
                for ids in query_ids.split(128):
                    h = encode(model, graph, z, ids, members, mix)
                    for i, r in enumerate(TARGET_RELATIONS):
                        scores[r].append(model.score(h, i).cpu().numpy())
                scores = {r: np.concatenate(v) for r, v in scores.items()}
                if "ridge" in cfg:

                    def representations(ids):
                        return torch.cat(
                            [
                                encode(model, graph, z, chunk, members, mix)
                                for chunk in ids.split(128)
                            ]
                        )

                    # Solve in FP32 with IEEE precision for the regularized readout.
                    torch.set_float32_matmul_precision("highest")
                    scores, readout = ridge_scores(
                        representations(known_ids),
                        representations(query_ids),
                        target,
                        cfg["ridge"],
                    )
                    torch.set_float32_matmul_precision("high")
            metrics = summarize(scores, candidates, query, truth)
            record = dict(
                epoch=epoch,
                mrr=float(metrics["macro_mrr"]),
                hits1=mean(d["hits_at_1"] for d in metrics["relations"].values()),
            )
            trace.append(record)
            print(json.dumps(record), flush=True)
    result = dict(config=cfg, seed=seed, trace=trace)
    if final:
        result["relations"] = metrics["relations"]
        result["covered"] = sum(d["edges"] for d in metrics["relations"].values())
        result["test_edges"] = sum(
            len(ts) for r in TARGET_RELATIONS for ts in truth[r].values()
        )
        assert 0 < result["covered"] <= result["test_edges"]
        torch.save(
            dict(
                config=cfg,
                seed=seed,
                epochs=epochs,
                state_dict=model.state_dict(),
                candidates=candidates,
                **({"ridge_readout": readout} if "ridge" in cfg else {}),
            ),
            output / f"{kind}_seed{seed}.pt",
        )
        np.savez_compressed(output / f"{kind}_seed{seed}_scores.npz", **scores)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", required=True, choices=("rgcn", "compgcn", "conve", "complex")
    )
    p.add_argument("--trial", type=int)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    trials = configs(args.model)
    if args.trial is not None:
        result = run(args.model, trials[args.trial], args.device, args.seed)
        path = OUTPUT / f"{args.model}_trial{args.trial}.json"
    else:
        saved = [
            json.loads((OUTPUT / f"{args.model}_trial{i}.json").read_text())
            for i in range(len(trials))
        ]
        choice, winner = max(
            ((t["config"], r) for t in saved for r in t["trace"]),
            key=lambda pair: pair[1]["mrr"],
        )
        result = run(args.model, choice, args.device, args.seed, winner["epoch"])
        result["validation"] = winner
        path = OUTPUT / f"{args.model}_seed{args.seed}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
