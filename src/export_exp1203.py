"""Export the December 2 DOI benchmark from saved scores, without model fitting."""

import csv
import gzip
import io
import json
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_filtered_doi import FILTERED_GRAPH, RESULT_DIR, load_split
from compare_compgcn_training_sizes import SIZES, graph_candidates
from compare_refined_mof import MODELS, SEEDS, by_paper, candidates_for, ranks, targets
from train_compgcn_pytorch import TARGET_RELATIONS, read_csv, read_triples
from train_path_ranker import (
    TOP_K,
    divide,
    incidence,
    molecular_features,
    nearest_features,
    rank_order,
    synthesis_labels,
)

OUTPUT = RESULT_DIR / "exp1203"
MAIN = RESULT_DIR / "mrr_refinement"
ABLATION = RESULT_DIR / "compgcn_kernel_ablation" / "depth_3"
SCALE = RESULT_DIR / "compgcn_training_sizes"
CASES = ("DALQEO", "QUCNUY", "YICGOI")
RELATIONS = TARGET_RELATIONS


@contextmanager
def table(name, fields):
    path = OUTPUT / name
    if path.suffix == ".gz":
        with (
            path.open("wb") as raw,
            gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed,
        ):
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                yield writer
    else:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            yield writer


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def kernel_scores(triples, labels, train, queries, candidates, split):
    all_mofs = train | set(queries)
    direct = defaultdict(set)
    for head, rel, tail in triples:
        if rel == "hasKernel" and head in all_mofs:
            direct[head].add(tail)
    mofs = sorted(all_mofs)
    index = {head: i for i, head in enumerate(mofs)}
    support = sorted(train)
    source = np.array([index[head] for head in support])
    query = np.array([index[head] for head in queries])
    _, weighted, total = molecular_features(direct, mofs, use_similarity=True)
    intersection = (weighted[query] @ weighted[source].T).toarray()
    # load_split verifies that every test DOI is disjoint from the training DOIs.
    similarity = divide(
        intersection, total[query, None] + total[None, source] - intersection
    )
    best = np.argsort(-similarity, axis=1, kind="stable")[:, :TOP_K]
    source_dois = [split[head]["doi"] for head in support]
    frequency, votes, supporters = {}, {}, {}
    for rel, tails in candidates.items():
        matrix = incidence(
            [labels[head] for head in support],
            {(rel, tail): i for i, tail in enumerate(tails)},
        )
        counts = np.asarray(matrix.sum(axis=0))
        frequency[rel] = np.broadcast_to(counts, (len(queries), len(tails)))
        features = nearest_features(similarity, matrix, source_dois)
        votes[rel] = features["top50_weighted_votes"]
        supporters[rel] = features["top50_distinct_mofs"]
    return frequency, votes, supporters, support, similarity, best


def export_run(
    run,
    scores,
    positions,
    metrics,
    pool,
    queries,
    candidates,
    labels,
    node_labels,
    writers,
):
    model, seed, size = run
    metrics_out, top_out, truth_out = writers
    for rel, tails in candidates.items():
        values = None if scores is None else scores[rel]
        pos = positions[rel]
        assert pos.shape == (len(queries), len(tails))
        tail_index = {tail: i for i, tail in enumerate(tails)}
        gold_by_query = [
            sorted(tail for label_rel, tail in labels[head] if label_rel == rel)
            for head in queries
        ]
        top = np.argsort(pos, axis=1)[:, :5]
        ranks_for_metrics = []
        for row, (head, gold) in enumerate(zip(queries, gold_by_query)):
            prefix = (model, seed, size, head, rel)
            for rank, col in enumerate(top[row], 1):
                tail = tails[col]
                top_out.writerow(
                    (
                        *prefix,
                        rank,
                        tail,
                        node_labels[tail],
                        "" if values is None else float(values[row, col]),
                        int(tail in gold),
                    )
                )
            covered = sorted(
                (pos[row, tail_index[tail]], tail)
                for tail in gold
                if tail in tail_index
            )
            ranks_by_tail = {
                tail: (int(rank + 1), int(rank + 1 - skipped))
                for skipped, (rank, tail) in enumerate(covered)
            }
            for tail in gold:
                raw, filtered = ranks_by_tail.get(tail, ("", ""))
                score = (
                    ""
                    if not raw or values is None
                    else float(values[row, tail_index[tail]])
                )
                truth_out.writerow(
                    (
                        *prefix,
                        tail,
                        node_labels[tail],
                        int(bool(raw)),
                        raw,
                        filtered,
                        score,
                    )
                )
            ranks_for_metrics.extend(filtered for _, filtered in ranks_by_tail.values())
        test_edges = sum(map(len, gold_by_query))
        evaluated = len(ranks_for_metrics)
        assert evaluated == metrics[rel].get("edges", metrics[rel].get("covered_edges"))
        filtered_ranks = np.array(ranks_for_metrics)
        measures = {
            "mrr": np.mean(1 / filtered_ranks),
            **{f"hits_at_{k}": np.mean(filtered_ranks <= k) for k in (1, 3, 10)},
        }
        np.testing.assert_allclose(
            list(measures.values()),
            [metrics[rel][key] for key in measures],
            atol=1e-10,
            rtol=0,
        )
        metrics_out.writerow(
            (
                model,
                seed,
                size,
                pool,
                rel,
                len(tails),
                test_edges,
                evaluated,
                test_edges - evaluated,
                evaluated / test_edges,
                *measures.values(),
            )
        )


def export_doi(papers, groups, gold, runs):
    counts, baseline_rr, baseline_hits = by_paper(runs["kernel_knn"], gold, groups)
    draws = np.random.default_rng(42).multinomial(
        len(papers),
        np.full(len(papers), 1 / len(papers)),
        size=2000,
    )
    edge_totals = counts.sum(axis=0)
    boot_counts = draws @ counts
    assert (boot_counts > 0).all()
    totals = {
        run: by_paper(positions, gold, groups)[1:] for run, positions in runs.items()
    }
    totals["compgcn_seed_mean"] = np.mean(
        [totals[f"compgcn_seed{seed}"] for seed in SEEDS],
        axis=0,
    )
    with table(
        "paired_doi_scores.csv",
        (
            "run",
            "doi",
            "relation",
            "scored_edges",
            "sum_reciprocal_rank",
            "hits_at_1_count",
        ),
    ) as out:
        for run, (rr, hits) in totals.items():
            for i, doi in enumerate(papers):
                out.writerows(
                    (run, doi, rel, int(counts[i, j]), rr[i, j], hits[i, j])
                    for j, rel in enumerate(RELATIONS)
                )
    with table(
        "paired_doi_intervals.csv",
        (
            "run",
            "baseline",
            "metric",
            "relation",
            "test_dois",
            "dois_with_scored_edges",
            "scored_edges",
            "compgcn",
            "kernel_knn",
            "delta",
            "ci_95_low",
            "ci_95_high",
        ),
    ) as out:
        for run, (rr, hits) in totals.items():
            if run == "kernel_knn":
                continue
            for metric, values, baseline in (
                ("mrr", rr, baseline_rr),
                ("hits_at_1", hits, baseline_hits),
            ):
                model_rate = values.sum(axis=0) / edge_totals
                base_rate = baseline.sum(axis=0) / edge_totals
                samples = (draws @ (values - baseline)) / boot_counts
                lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
                for j, rel in enumerate(RELATIONS):
                    out.writerow(
                        (
                            run,
                            "kernel_knn",
                            metric,
                            rel,
                            len(papers),
                            np.count_nonzero(counts[:, j]),
                            int(edge_totals[j]),
                            model_rate[j],
                            base_rate[j],
                            model_rate[j] - base_rate[j],
                            lo[j],
                            hi[j],
                        )
                    )
                lo, hi = np.quantile(samples.mean(axis=1), [0.025, 0.975])
                out.writerow(
                    (
                        run,
                        "kernel_knn",
                        metric,
                        "macro",
                        len(papers),
                        len(papers),
                        int(edge_totals.sum()),
                        model_rate.mean(),
                        base_rate.mean(),
                        (model_rate - base_rate).mean(),
                        lo,
                        hi,
                    )
                )


def export_cases(queries, candidates, labels, node_labels, split, kernel, methods):
    frequency, _, supporters, support, similarity, best = kernel
    rows = {split[head]["refcode"]: (i, head) for i, head in enumerate(queries)}
    with (
        table(
            "case_scores.csv",
            (
                "refcode",
                "mof_id",
                "method",
                "relation",
                "tail_id",
                "label",
                "score",
                "raw_rank",
                "is_true",
                "filtered_rank",
                "training_mof_count",
                "voting_mofs",
            ),
        ) as scores_out,
        table(
            "case_neighbors.csv",
            (
                "refcode",
                "mof_id",
                "neighbor_rank",
                "train_mof_id",
                "train_refcode",
                "train_doi",
                "weighted_jaccard",
                "train_synthesis_labels",
            ),
        ) as neighbors_out,
    ):
        for refcode in CASES:
            row, head = rows[refcode]
            for name, (scores, positions) in methods.items():
                for rel, tails in candidates.items():
                    gold = {
                        tail for label_rel, tail in labels[head] if label_rel == rel
                    }
                    candidate_rank = positions[rel][row]
                    order = sorted(
                        range(len(tails)), key=lambda col: candidate_rank[col]
                    )
                    skipped = 0
                    for col in order:
                        tail = tails[col]
                        rank = int(candidate_rank[col]) + 1
                        hit = tail in gold
                        scores_out.writerow(
                            (
                                refcode,
                                head,
                                name,
                                rel,
                                tail,
                                node_labels[tail],
                                float(scores[rel][row, col]),
                                rank,
                                int(hit),
                                rank - skipped if hit else "",
                                int(frequency[rel][row, col]),
                                int(supporters[rel][row, col])
                                if name == "kernel_knn"
                                else "",
                            )
                        )
                        skipped += hit
                    for tail in sorted(gold.difference(tails)):
                        scores_out.writerow(
                            (
                                refcode,
                                head,
                                name,
                                rel,
                                tail,
                                node_labels[tail],
                                "",
                                "",
                                1,
                                "",
                                0,
                                "",
                            )
                        )
            for rank, source in enumerate(best[row], 1):
                weight = float(similarity[row, source])
                if weight <= 0:
                    break
                neighbor = support[source]
                conditions = defaultdict(list)
                for rel, tail in sorted(labels[neighbor]):
                    conditions[rel].append(
                        {"tail_id": tail, "label": node_labels[tail]}
                    )
                neighbors_out.writerow(
                    (
                        refcode,
                        head,
                        rank,
                        neighbor,
                        split[neighbor]["refcode"],
                        split[neighbor]["doi"],
                        weight,
                        json.dumps(conditions, ensure_ascii=False),
                    )
                )


def main():
    OUTPUT.mkdir(exist_ok=True)
    rows, _, _, train, test = load_split()
    queries = sorted(test)
    split = {row["mof_id"]: row for row in rows}
    triples = read_triples(FILTERED_GRAPH / "triples.tsv")
    labels = synthesis_labels(triples)
    node_labels = {
        row["id"]: row["label"] for row in read_csv(FILTERED_GRAPH / "nodes.csv")
    }
    test_edges = {(head, rel, tail) for head in test for rel, tail in labels[head]}
    assert test_edges == set(read_triples(RESULT_DIR / "test_synthesis.tsv"))
    pools = {"main": candidates_for(labels, train), "scale": graph_candidates()}
    with table("test_queries.csv", ("row_index", "mof_id", "refcode", "doi")) as out:
        out.writerows(
            (i, head, split[head]["refcode"], split[head]["doi"])
            for i, head in enumerate(queries)
        )
    with table(
        "candidates.csv", ("pool", "relation", "column_index", "tail_id", "label")
    ) as out:
        for pool, candidates in pools.items():
            for rel, tails in candidates.items():
                out.writerows(
                    (pool, rel, i, tail, node_labels[tail])
                    for i, tail in enumerate(tails)
                )

    kernel = kernel_scores(triples, labels, train, queries, pools["main"], split)
    frequency, votes, *_ = kernel
    baseline = read_json(RESULT_DIR / "path_diagnosis.json")["relations"]
    with np.load(MAIN / "path_reference_ranks.npz") as saved:
        path_positions = dict(saved)
    run_positions = {}
    case_methods = {}
    with table(
        "per_relation.csv",
        (
            "model",
            "seed",
            "train_mofs",
            "pool",
            "relation",
            "candidates",
            "test_edges",
            "scored_edges",
            "uncovered_edges",
            "coverage",
            "mrr",
            "hits_at_1",
            "hits_at_3",
            "hits_at_10",
        ),
    ) as metrics_out:
        for pool, candidates in pools.items():
            with (
                table(
                    f"{pool}_top5.csv.gz",
                    (
                        "model",
                        "seed",
                        "train_mofs",
                        "mof_id",
                        "relation",
                        "raw_rank",
                        "tail_id",
                        "label",
                        "score",
                        "is_true",
                    ),
                ) as top_out,
                table(
                    f"{pool}_true_ranks.csv.gz",
                    (
                        "model",
                        "seed",
                        "train_mofs",
                        "mof_id",
                        "relation",
                        "tail_id",
                        "label",
                        "covered",
                        "raw_rank",
                        "filtered_rank",
                        "score",
                    ),
                ) as truth_out,
            ):
                writers = (metrics_out, top_out, truth_out)
                if pool == "main":
                    for model, key, scores in (
                        ("frequency", "frequency", frequency),
                        ("kernel_knn", "kernel", votes),
                        ("joint_path", "joint", None),
                    ):
                        positions = (
                            path_positions
                            if scores is None
                            else {
                                rel: np.argsort(
                                    rank_order(scores[rel], frequency[rel]), axis=1
                                )
                                for rel in RELATIONS
                            }
                        )
                        export_run(
                            (model, "", 6000),
                            scores,
                            positions,
                            {rel: baseline[rel][key] for rel in RELATIONS},
                            pool,
                            queries,
                            candidates,
                            labels,
                            node_labels,
                            writers,
                        )
                        if scores is not None:
                            case_methods[model] = (scores, positions)
                        if model == "kernel_knn":
                            run_positions[model] = positions
                    saved_runs = [
                        (MAIN, model, model, seed, 6000)
                        for model in MODELS
                        for seed in SEEDS
                    ] + [(ABLATION, "compgcn", "compgcn_k1_k2_k3", 42, 6000)]
                else:
                    saved_runs = [
                        (
                            SCALE / f"train_{size}",
                            "compgcn",
                            "compgcn_k1_k2_k3",
                            42,
                            size,
                        )
                        for size in SIZES
                    ]
                for directory, kind, model, seed, size in saved_runs:
                    stem = f"{kind}_seed{seed}"
                    with np.load(directory / f"{stem}_scores.npz") as saved:
                        scores = dict(saved)
                    positions = ranks(scores)
                    export_run(
                        (model, seed, size),
                        scores,
                        positions,
                        read_json(directory / f"{stem}.json")["relations"],
                        pool,
                        queries,
                        candidates,
                        labels,
                        node_labels,
                        writers,
                    )
                    if pool == "main" and kind == "compgcn":
                        run_positions[f"{model}_seed{seed}"] = positions
                        if directory == ABLATION:
                            case_methods[model] = (scores, positions)

    papers, groups = np.unique(
        [split[head]["doi"] for head in queries], return_inverse=True
    )
    assert len(papers) == 407
    export_doi(papers, groups, targets(labels, queries, pools["main"]), run_positions)
    export_cases(
        queries, pools["main"], labels, node_labels, split, kernel, case_methods
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
