"""Verify filtered ranks and compare individual checkpoints by DOI."""

import argparse
import csv
import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from benchmark_filtered_doi import FILTERED_GRAPH, RESULT_DIR, load_split
from mof_structure_spectrum import OUTPUT
from rgcn_mrr import OUTPUT as ONE_HOP_OUTPUT
from train_compgcn_pytorch import MODES, TARGET_RELATIONS, read_triples
from train_path_ranker import PathFeatures, model_inputs, rank_order, synthesis_labels

MODELS = ("rgcn", "compgcn", "conve", "complex")
SEEDS = (42, 43, 44)


def path_scores(triples, train, test, dois):
    """Apply the published path checkpoint, matching sklearn's float32 standardization."""
    reference = json.loads((RESULT_DIR / "path_diagnosis.json").read_text())
    builder = PathFeatures(
        {t for t in triples if t[1] in MODES["SP"]},
        train | test,
        synthesis_labels(triples),
        dois,
    )
    result = {}
    for r in TARGET_RELATIONS:
        extracted = builder.extract(test, train, True, r, all_inventory=False)
        params = reference["relations"][r]["fit"]
        weights = params["feature_weights_on_standardized_log1p_features"]
        inputs = model_inputs(extracted, list(weights))
        for name in ("feature_centers", "feature_scales"):
            values = np.array([params[name][k] for k in weights])
            if name == "feature_centers":
                inputs -= values
            else:
                inputs /= values
        logits = inputs @ np.array(list(weights.values())) + params["intercept"]
        order = rank_order(
            logits.reshape(extracted[2].shape), extracted[3]["prior.training_mof_count"]
        )
        result[r] = np.argsort(order, axis=1).astype(np.int32)
    np.savez_compressed(OUTPUT / "path_reference_ranks.npz", **result)


def candidates_for(labels, support):
    return {
        r: sorted({t for h in support for rel, t in labels[h] if rel == r})
        for r in TARGET_RELATIONS
    }


def targets(labels, heads, candidates):
    gold = {}
    for r in TARGET_RELATIONS:
        columns = {t: i for i, t in enumerate(candidates[r])}
        gold[r] = [
            np.array(
                [columns[t] for rel, t in labels[h] if rel == r and t in columns],
                dtype=int,
            )
            for h in heads
        ]
    return gold


def by_paper(positions, gold, group):
    shape = (group.max() + 1, len(TARGET_RELATIONS))
    counts, rr, hits = (np.zeros(shape) for _ in range(3))
    for col, r in enumerate(TARGET_RELATIONS):
        rel_positions = positions[r]
        for row, columns in enumerate(gold[r]):
            ranks = np.sort(rel_positions[row, columns]) + 1 - np.arange(len(columns))
            counts[group[row], col] += len(ranks)
            rr[group[row], col] += (1 / ranks).sum()
            hits[group[row], col] += (ranks == 1).sum()
    return counts, rr, hits


def ranks(scores):
    assert all(np.isfinite(values).all() for values in scores.values())
    return {
        r: np.argsort(np.argsort(-values, axis=1, kind="stable"), axis=1)
        for r, values in scores.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path-reference", action="store_true")
    p.add_argument(
        "--one-hop", action="store_true", help="Verify the one-layer R-GCN runs."
    )
    args = p.parse_args()
    rows, _, _, train, test = load_split()
    dois = {r["mof_id"]: r["doi"].strip().lower() for r in rows}
    triples = read_triples(FILTERED_GRAPH / "triples.tsv")
    if args.path_reference:
        with threadpool_limits(limits=1):
            path_scores(triples, train, test, dois)
        return
    labels = synthesis_labels(triples)
    reference_edges = read_triples(RESULT_DIR / "test_synthesis.tsv")
    assert len(reference_edges) == len(set(reference_edges))
    assert set(reference_edges) == {(h, r, t) for h in test for r, t in labels[h]}
    assert {r for _, r, _ in reference_edges} == set(TARGET_RELATIONS)
    query = sorted(test)
    cands = candidates_for(labels, train)
    gold = targets(labels, query, cands)
    papers, group = np.unique([dois[h] for h in query], return_inverse=True)
    assert len(papers) == 407
    rng = np.random.default_rng(42)
    samples = rng.multinomial(
        len(papers), np.ones(len(papers)) / len(papers), size=2000
    )
    path = json.loads((RESULT_DIR / "path_diagnosis.json").read_text())
    with np.load(OUTPUT / "path_reference_ranks.npz") as raw:
        assert all(
            raw[r].shape == (len(query), len(cands[r])) for r in TARGET_RELATIONS
        )
        count, baseline, _ = by_paper(raw, gold, group)
    assert count.sum() == sum(
        len(indices) for per_relation in gold.values() for indices in per_relation
    )
    assert np.allclose(
        baseline.sum(0) / count.sum(0),
        [path["relations"][r]["joint"]["mrr"] for r in TARGET_RELATIONS],
        atol=1e-7,
        rtol=0,
    )
    if args.one_hop:
        verification = {}
        for seed in SEEDS:
            data = json.loads((ONE_HOP_OUTPUT / f"rgcn_seed{seed}.json").read_text())
            checkpoint = torch.load(
                ONE_HOP_OUTPUT / f"rgcn_seed{seed}.pt",
                map_location="meta",
                weights_only=True,
            )
            assert checkpoint["candidates"] == cands and checkpoint["seed"] == seed
            assert (
                checkpoint["config"] == data["config"]
                and checkpoint["epoch"] == data["epochs"]
            )
            with np.load(ONE_HOP_OUTPUT / f"rgcn_seed{seed}_scores.npz") as raw:
                _, rr, hits = by_paper(ranks(raw), gold, group)
            relation_mrr = rr.sum(0) / count.sum(0)
            np.testing.assert_allclose(
                relation_mrr,
                [data["relations"][r]["mrr"] for r in TARGET_RELATIONS],
                atol=1e-9,
            )
            mrr_draws = ((samples @ rr) / (samples @ count)).mean(1)
            verification[seed] = dict(
                mrr=relation_mrr.mean(),
                hits1=(hits.sum(0) / count.sum(0)).mean(),
                doi_bootstrap_mrr_ci=np.quantile(mrr_draws, [0.025, 0.975]).tolist(),
            )
        values = [row["mrr"] for row in verification.values()]
        report = dict(
            seeds=verification,
            mean_mrr=np.mean(values),
            sample_sd=np.std(values, ddof=1),
        )
        (ONE_HOP_OUTPUT / "verification.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        return
    out = []
    relations = []
    averages = []
    for model in MODELS:
        seeds_rr, seeds_hits = [], []
        for seed in SEEDS:
            data = json.loads((OUTPUT / f"{model}_seed{seed}.json").read_text())
            checkpoint = torch.load(
                OUTPUT / f"{model}_seed{seed}.pt",
                map_location="meta",
                weights_only=True,
            )
            assert checkpoint["candidates"] == cands and checkpoint["seed"] == seed
            assert checkpoint["config"] == data["config"]
            assert checkpoint["epochs"] == data["validation"]["epoch"]
            with np.load(OUTPUT / f"{model}_seed{seed}_scores.npz") as raw:
                scores = dict(raw)
            assert all(
                scores[r].shape == (len(query), len(cands[r])) for r in TARGET_RELATIONS
            )
            _, rr, hits = by_paper(ranks(scores), gold, group)
            seeds_rr.append(rr)
            seeds_hits.append(hits)
            rel_mrr = rr.sum(0) / count.sum(0)
            rel_hits = hits.sum(0) / count.sum(0)
            np.testing.assert_allclose(
                rel_mrr,
                [data["relations"][r]["mrr"] for r in TARGET_RELATIONS],
                atol=1e-9,
            )
            np.testing.assert_allclose(
                rel_hits,
                [data["relations"][r]["hits_at_1"] for r in TARGET_RELATIONS],
                atol=1e-9,
            )
            for i, r in enumerate(TARGET_RELATIONS):
                relations.append(
                    dict(
                        model=model,
                        seed=seed,
                        relation=r,
                        covered_edges=int(count[:, i].sum()),
                        mrr=rel_mrr[i],
                        hits1=rel_hits[i],
                    )
                )
            delta = ((samples @ (rr - baseline)) / (samples @ count)).mean(1)
            lo, hi = np.quantile(delta, [0.025, 0.975])
            out.append(
                dict(
                    model=model,
                    seed=seed,
                    mrr=rel_mrr.mean(),
                    macro_hits1=rel_hits.mean(),
                    all_edges_micro_hits1=hits.sum() / len(reference_edges),
                    delta_vs_path=((rr - baseline).sum(0) / count.sum(0)).mean(),
                    delta_ci_low=lo,
                    delta_ci_high=hi,
                )
            )
        average_rr = np.mean(seeds_rr, axis=0)
        average_hits = np.mean(seeds_hits, axis=0)
        draws = ((samples @ (average_rr - baseline)) / (samples @ count)).mean(1)
        delta_lo, delta_hi = np.quantile(draws, [0.025, 0.975])
        averages.append(
            dict(
                model=model,
                mean_mrr=(average_rr.sum(0) / count.sum(0)).mean(),
                seed_sd=np.std(
                    [(x.sum(0) / count.sum(0)).mean() for x in seeds_rr], ddof=1
                ),
                mean_macro_hits1=(average_hits.sum(0) / count.sum(0)).mean(),
                mean_all_edges_micro_hits1=average_hits.sum() / len(reference_edges),
                delta_vs_path=((average_rr - baseline).sum(0) / count.sum(0)).mean(),
                delta_ci_low=delta_lo,
                delta_ci_high=delta_hi,
            )
        )
    for name, values in [
        ("comparison.csv", out),
        ("per_relation.csv", relations),
        ("mean_by_model.csv", averages),
    ]:
        with (OUTPUT / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=values[0])
            writer.writeheader()
            writer.writerows(values)
    (OUTPUT / "verification.json").write_text(
        json.dumps(
            dict(
                test_dois=len(papers),
                test_mofs=len(test),
                synthesis_edges=len(reference_edges),
                covered_edges=int(count.sum()),
                reference_mrr=path["macro"]["joint"]["mrr"],
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
