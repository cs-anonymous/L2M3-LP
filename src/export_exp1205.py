"""Export the corrected benchmark, mixture metrics, and DOI-paired intervals."""

import csv
import gzip
import io
import json
from collections import Counter, defaultdict
from contextlib import contextmanager
from statistics import mean, stdev

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_filtered_doi import load_split
from build_exp1205 import (
    BASE_GRAPH,
    FINAL_GRAPH,
    RELATIONS as MEDIA,
    digest,
    read_edges,
    write_csv,
    write_json,
)
from compare_compgcn_training_sizes import SIZES, training_subsets
from compare_refined_mof import candidates_for, ranks
from export_exp1203 import kernel_scores
from run_exp1205 import RESULTS, SEEDS, experiment
from train_compgcn_pytorch import TARGET_RELATIONS, read_csv
from train_path_ranker import rank_order, synthesis_labels


RELATIONS = TARGET_RELATIONS
METRICS = ("mrr", "hits_at_1", "hits_at_3", "hits_at_10")
KS = (1, 3, 10)
MIXTURE_KS = (3, 5, 10)
CASES = {"DALQEO", "QUCNUY", "YICGOI"}
COMMON_MIN = 20
BOOTSTRAP_SEED = 42
BOOTSTRAP_DRAWS = 2000


@contextmanager
def output_text(name):
    path = RESULTS / name
    if path.suffix == ".gz":
        with (
            path.open("wb") as raw,
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed,
        ):
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                yield stream
    else:
        with path.open("w", encoding="utf-8", newline="") as stream:
            yield stream


@contextmanager
def csv_output(name, fields):
    with output_text(name) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        yield writer


def dict_rows(name, rows):
    write_csv(RESULTS / name, list(rows[0]), (row.values() for row in rows))


def metrics(ranks_):
    if not ranks_:
        return dict.fromkeys(METRICS)
    values = np.asarray(ranks_)
    return dict(
        zip(
            METRICS,
            [float((1 / values).mean()), *(float((values <= k).mean()) for k in KS)],
        )
    )


def describe(ranked, truth_count, candidate_count):
    return dict(
        test_edges=truth_count,
        scored_edges=len(ranked),
        candidates=candidate_count,
        coverage=len(ranked) / truth_count if truth_count else None,
        **metrics(ranked),
    )


def load_model(name, seed, pool, queries, graph_sha):
    directory = RESULTS / name
    result = json.loads((directory / f"compgcn_seed{seed}.json").read_text())
    score_file = directory / f"compgcn_seed{seed}_scores.npz"
    assert result["graph_sha256"] == graph_sha and result["scores_sha256"] == digest(
        score_file
    )
    with np.load(score_file) as archive:
        scores = {relation: archive[relation] for relation in RELATIONS}
    for relation, values in scores.items():
        assert values.shape == (len(queries), len(pool[relation]))
    return scores, result


def rank_truth(position, columns, truth):
    covered = sorted(
        (int(position[columns[tail]]) + 1, tail) for tail in truth if tail in columns
    )
    return {
        tail: (rank, rank - skipped) for skipped, (rank, tail) in enumerate(covered)
    }


def evaluate(name, seed, positions, pool, queries, gold, expected=None):
    rows, ranks_by_query = [], {}
    for relation in RELATIONS:
        columns = {tail: column for column, tail in enumerate(pool[relation])}
        observed, ranked = 0, []
        for index, head in enumerate(queries):
            truth = gold[head][relation]
            mapped = rank_truth(positions[relation][index], columns, truth)
            ranks_by_query[head, relation] = mapped
            observed += len(truth)
            ranked.extend(filtered for _, filtered in mapped.values())
        summary = describe(ranked, observed, len(columns))
        if expected is not None:
            reference = expected["relations"][relation]
            assert summary["scored_edges"] == reference["edges"]
            np.testing.assert_allclose(
                [summary[metric] for metric in METRICS],
                [reference[metric] for metric in METRICS],
                atol=1e-10,
                rtol=0,
            )
        rows.append(dict(model=name, seed=seed, relation=relation, **summary))
    if expected is not None:
        assert sum(row["test_edges"] for row in rows) == expected["test_edges"]
    rows.append(
        dict(
            model=name,
            seed=seed,
            relation="macro",
            test_edges=sum(row["test_edges"] for row in rows),
            scored_edges=sum(row["scored_edges"] for row in rows),
            candidates=None,
            coverage=sum(row["scored_edges"] for row in rows)
            / sum(row["test_edges"] for row in rows),
            **{metric: mean(row[metric] for row in rows) for metric in METRICS},
        )
    )
    return rows, ranks_by_query


def export_candidates(old, new, train, test, labels):
    old_pool, new_pool = (candidates_for(dataset, train) for dataset in (old, new))
    changes, summary = [], []
    for relation in RELATIONS:
        before, after = set(old_pool[relation]), set(new_pool[relation])
        for tail in sorted(before ^ after):
            changes.append(
                (relation, tail, labels[tail], "added" if tail in after else "removed")
            )
        old_edges, new_edges = (
            {(h, t) for h in test for r, t in dataset[h] if r == relation}
            for dataset in (old, new)
        )
        counts = [len(edges) for edges in (old_edges, new_edges)]
        scored = [
            sum(t in pool for _, t in edges)
            for edges, pool in ((old_edges, before), (new_edges, after))
        ]
        common = sum(t in before & after for _, t in old_edges & new_edges)
        summary.append(
            dict(
                relation=relation,
                old_candidates=len(before),
                new_candidates=len(after),
                added_candidates=len(after - before),
                removed_candidates=len(before - after),
                old_test_edges=counts[0],
                new_test_edges=counts[1],
                old_scored_edges=scored[0],
                new_scored_edges=scored[1],
                old_coverage=scored[0] / counts[0],
                new_coverage=scored[1] / counts[1],
                shared_test_edges=len(old_edges & new_edges),
                shared_scored_edges=common,
            )
        )
    write_csv(
        RESULTS / "candidate_changes.csv",
        ("relation", "tail_id", "label", "change"),
        changes,
    )
    dict_rows("coverage_before_after.csv", summary)
    return new_pool


def export_rankings(runs, pool, queries, gold, rows, labels):
    prefix = ("model", "seed", "mof_id", "refcode", "doi", "relation")
    fields = ("tail_id", "label", "score")
    case_rows = defaultdict(dict)
    with (
        csv_output("top10.csv.gz", (*prefix, "raw_rank", *fields, "is_true")) as top,
        csv_output(
            "true_ranks.csv.gz",
            (*prefix, *fields, "raw_rank", "filtered_rank", "covered"),
        ) as truth,
    ):
        for (name, seed), (scores, positions, ranked) in runs.items():
            for relation in RELATIONS:
                tails = pool[relation]
                columns = {tail: column for column, tail in enumerate(tails)}
                ordered = np.argsort(positions[relation], axis=1)[:, :10]
                for index, head in enumerate(queries):
                    metadata = rows[head]
                    context = (
                        name,
                        seed,
                        head,
                        metadata["refcode"],
                        metadata["doi"],
                        relation,
                    )
                    observed = gold[head][relation]
                    top_rows, true_rows = [], []
                    for rank, column in enumerate(ordered[index], 1):
                        tail = tails[column]
                        values = (
                            rank,
                            tail,
                            labels[tail],
                            float(scores[relation][index, column]),
                            int(tail in observed),
                        )
                        top.writerow((*context, *values))
                        top_rows.append(
                            dict(zip(("raw_rank", *fields, "is_true"), values))
                        )
                    for tail in sorted(observed):
                        raw, filtered = ranked[head, relation].get(tail, (None, None))
                        score = (
                            None
                            if raw is None
                            else float(scores[relation][index, columns[tail]])
                        )
                        values = (
                            tail,
                            labels[tail],
                            score,
                            raw,
                            filtered,
                            int(raw is not None),
                        )
                        truth.writerow((*context, *values))
                        true_rows.append(
                            dict(
                                zip(
                                    (*fields, "raw_rank", "filtered_rank", "covered"),
                                    values,
                                )
                            )
                        )
                    if metadata["refcode"] in CASES:
                        case_rows[head][
                            name if seed is None else f"{name}_seed{seed}", relation
                        ] = dict(top10=top_rows, true_ranks=true_rows)
    return case_rows


def mixture_groups(source, queries, labels):
    cohorts = defaultdict(list)
    chemistry = defaultdict(set)
    alternatives = []
    for head in queries:
        record = source[head]
        for relation in MEDIA.values():
            groups = [g for g in record["media_groups"] if g["relation"] == relation]
            branches = [a for a in record["alternatives"] if a["relation"] == relation]
            if branches:
                alternatives.extend((head, branch) for branch in branches)
            if not groups:
                continue
            indexed = list(enumerate(groups))
            _, primary = max(
                indexed, key=lambda item: (len(item[1]["component_ids"]), -item[0])
            )
            tails = tuple(primary["component_ids"])
            # Retain the step with the most simultaneous components for MOF-level scoring.
            if not branches:
                size = len(tails)
                group = str(size) if size < 3 else "3+"
                cohorts[relation, group].append((head, primary["group_id"], tails))
            all_tails = {tail for g in groups for tail in g["component_ids"]}
            water = "with_water" if "P1962" in all_tails else "without_water"
            dmf = (
                "with_DMF"
                if any(labels[t] == "N,N-dimethylformamide" for t in all_tails)
                else "without_DMF"
            )
            for tail in all_tails:
                for tag in (water, dmf, f"{water}/{dmf}"):
                    chemistry[relation, tag].add((head, tail))
    return cohorts, chemistry, alternatives


def paired_intervals(runs, queries, rows, gold, ranked_by_run):
    papers = sorted({rows[h]["doi"].lower() for h in queries})
    paper_index = {doi: i for i, doi in enumerate(papers)}
    counts = np.zeros((len(papers), len(RELATIONS)), dtype=int)
    values = {run: np.zeros((*counts.shape, len(METRICS))) for run in runs}
    for i, relation in enumerate(RELATIONS):
        for head in queries:
            index = paper_index[rows[head]["doi"].lower()]
            baseline = ranked_by_run["kernel3", None][head, relation]
            counts[index, i] += len(baseline)
            assert set(baseline) <= gold[head][relation]
            for run, data in values.items():
                items = ranked_by_run[run][head, relation]
                assert items.keys() == baseline.keys()
                for _, rank in items.values():
                    data[index, i] += [1 / rank, *(int(rank <= k) for k in KS)]
    models = [key for key in runs if key[0] == "compgcn"]
    values["compgcn_mean", None] = np.mean([values[key] for key in models], axis=0)
    base = values["kernel3", None]
    edge_counts = counts.sum(axis=0)
    draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        len(papers), np.full(len(papers), 1 / len(papers)), size=BOOTSTRAP_DRAWS
    )
    resampled_counts = draws @ counts
    assert (resampled_counts > 0).all()
    intervals = []
    for run in (*models, ("compgcn_mean", None)):
        result = values[run]
        for j, metric in enumerate(METRICS):
            comp = result[:, :, j].sum(axis=0) / edge_counts
            knn = base[:, :, j].sum(axis=0) / edge_counts
            samples = draws @ (result[:, :, j] - base[:, :, j]) / resampled_counts
            for i, relation in enumerate((*RELATIONS, "macro")):
                macro = relation == "macro"
                lo, hi = np.quantile(
                    samples.mean(axis=1) if macro else samples[:, i], (0.025, 0.975)
                )
                a, b = (comp.mean(), knn.mean()) if macro else (comp[i], knn[i])
                intervals.append(
                    dict(
                        model=run[0],
                        seed=run[1],
                        metric=metric,
                        relation=relation,
                        test_dois=len(papers),
                        scored_dois=np.count_nonzero(
                            counts.sum(axis=1) if macro else counts[:, i]
                        ),
                        scored_edges=edge_counts.sum() if macro else edge_counts[i],
                        compgcn=a,
                        kernel3=b,
                        delta=a - b,
                        ci_95_low=lo,
                        ci_95_high=hi,
                    )
                )
    dict_rows("paired_doi_intervals.csv", intervals)
    with csv_output(
        "paired_doi_scores.csv",
        (
            "model",
            "seed",
            "doi",
            "relation",
            "scored_edges",
            "sum_reciprocal_rank",
            "hits_1_count",
            "hits_3_count",
            "hits_10_count",
        ),
    ) as out:
        for (name, seed), array in values.items():
            out.writerows(
                (name, seed, doi, rel, counts[i, j], *array[i, j])
                for i, doi in enumerate(papers)
                for j, rel in enumerate(RELATIONS)
            )


def export_mixtures(runs, source, queries, rows, pool, labels, frequency):
    cohorts, chem_groups, alternatives = mixture_groups(source, queries, labels)
    query_index = {head: index for index, head in enumerate(queries)}
    columns = {
        rel: {tail: j for j, tail in enumerate(pool[rel])} for rel in MEDIA.values()
    }
    grouped, exact, chemistry, alternative_scores, group_assignments = (
        [],
        [],
        [],
        [],
        [],
    )
    for (relation, group), records in sorted(cohorts.items()):
        group_assignments.extend(
            (head, rows[head]["refcode"], relation, group, step, "|".join(tails))
            for head, step, tails in records
        )
    for head, alt in alternatives:
        group_assignments.append(
            (
                head,
                rows[head]["refcode"],
                alt["relation"],
                "or",
                alt["step_id"],
                "|".join(alt["component_ids"]),
            )
        )
    write_csv(
        RESULTS / "mixture_mofs.csv",
        ("mof_id", "refcode", "relation", "group", "source_group_id", "tail_ids"),
        group_assignments,
    )
    for (name, seed), (_, positions, ranks_by_query) in runs.items():
        for relation in MEDIA.values():
            rel_cols = columns[relation]
            for group in ("1", "2", "3+", "or"):
                records = cohorts.get((relation, group), ())
                if group == "or":
                    records = [
                        (head, alt["step_id"], alt["component_ids"])
                        for head, alt in alternatives
                        if alt["relation"] == relation
                    ]
                heads = {head for head, _, _ in records}
                found, observed = [], 0
                component_edges = set()
                all_covered = any_covered = 0
                hits = Counter()
                for head, _, tails in records:
                    truth = (
                        rank_truth(
                            positions[relation][query_index[head]], rel_cols, tails
                        )
                        if group == "or"
                        else ranks_by_query[head, relation]
                    )
                    if group == "or":
                        # The same MOF–component can occur in multiple mutually exclusive branches.
                        # Branch observations are scored separately and also counted as unique edges below.
                        component_edges.update((head, tail) for tail in tails)
                    present = [truth[tail] for tail in tails if tail in truth]
                    observed += len(tails)
                    found.extend(filtered for _, filtered in present)
                    raw_ranks = [raw for raw, _ in present]
                    any_covered += bool(raw_ranks)
                    all_covered += len(raw_ranks) == len(tails)
                    for k in MIXTURE_KS:
                        count = sum(raw <= k for raw in raw_ranks)
                        hits["any", k] += count > 0
                        hits["all", k] += count == len(tails)
                summary = describe(found, observed, len(rel_cols))
                grouped.append(
                    dict(
                        model=name,
                        seed=seed,
                        relation=relation,
                        group=group,
                        mofs=len(heads),
                        dois=len({rows[h]["doi"].lower() for h in heads}),
                        unique_mof_component_edges=len(component_edges)
                        if group == "or"
                        else observed,
                        branch_rows=len(records) if group == "or" else None,
                        **summary,
                    )
                )
                if group in ("2", "3+"):
                    for k in MIXTURE_KS:
                        exact.append(
                            dict(
                                model=name,
                                seed=seed,
                                relation=relation,
                                group=group,
                                top_k=k,
                                mofs=len(heads),
                                any_candidate_mofs=any_covered,
                                all_candidate_mofs=all_covered,
                                hit_any_mofs=hits["any", k],
                                hit_all_mofs=hits["all", k],
                                hit_any_rate=hits["any", k] / len(heads)
                                if heads
                                else None,
                                hit_all_rate=hits["all", k] / len(heads)
                                if heads
                                else None,
                            )
                        )
            training_counts = {
                tail: int(frequency[relation][0, i]) for tail, i in rel_cols.items()
            }
            for head in queries:
                for media_group in source[head]["media_groups"]:
                    if media_group["relation"] == relation:
                        for tail in media_group["component_ids"]:
                            count = training_counts.get(tail, 0)
                            tag = (
                                "common"
                                if count >= COMMON_MIN
                                else ("low_frequency" if count else "unseen")
                            )
                            chem_groups[relation, tag].add((head, tail))
            for (rel, tag), edges in sorted(chem_groups.items()):
                if rel != relation:
                    continue
                found = [
                    ranks_by_query[head, relation][tail][1]
                    for head, tail in sorted(edges)
                    if tail in ranks_by_query[head, relation]
                ]
                chemistry.append(
                    dict(
                        model=name,
                        seed=seed,
                        relation=relation,
                        group=tag,
                        mofs=len({h for h, _ in edges}),
                        dois=len({rows[h]["doi"].lower() for h, _ in edges}),
                        **describe(found, len(edges), len(rel_cols)),
                    )
                )
            for head, alt in alternatives:
                if alt["relation"] != relation:
                    continue
                alt_ranks = rank_truth(
                    positions[relation][query_index[head]],
                    rel_cols,
                    alt["component_ids"],
                )
                for tail in alt["component_ids"] or (None,):
                    raw, filtered = alt_ranks.get(tail, (None, None))
                    alternative_scores.append(
                        dict(
                            model=name,
                            seed=seed,
                            refcode=rows[head]["refcode"],
                            doi=rows[head]["doi"],
                            relation=relation,
                            step=alt["step_id"],
                            role=alt["stage"],
                            branch=alt["branch"],
                            original_branch=alt["raw"],
                            tail_id=tail,
                            label=labels.get(tail),
                            covered=int(raw is not None),
                            raw_rank=raw,
                            filtered_rank=filtered,
                        )
                    )
    dict_rows("mixture_component_metrics.csv", grouped)
    dict_rows("mixture_topk.csv", exact)
    dict_rows("medium_subgroups.csv", chemistry)
    dict_rows("alternative_branches.csv", alternative_scores)


def error_bars(main_rows):
    rows = []
    for relation in (*RELATIONS, "macro"):
        seeds = [
            row
            for row in main_rows
            if row["relation"] == relation and row["model"] == "compgcn"
        ]
        assert {row["seed"] for row in seeds} == set(SEEDS)
        for metric in METRICS:
            values = [
                next(row[metric] for row in seeds if row["seed"] == seed)
                for seed in SEEDS
            ]
            rows.append(
                dict(
                    relation=relation,
                    metric=metric,
                    n=3,
                    seed_42=values[0],
                    seed_43=values[1],
                    seed_44=values[2],
                    mean=mean(values),
                    sample_sd=stdev(values),
                )
            )
    dict_rows("compgcn_seed_error_bars.csv", rows)
    return rows


def export_ablations(
    triples, train, test, dois, graph_sha, queries, pool, gold, main_rows
):
    summaries, details = [], []
    reference = main_rows["compgcn", 42]
    items = [("depth", setting) for setting in (1, 2, 3)] + [
        ("size", size) for size in SIZES
    ]
    for mode, setting in items:
        name = f"{mode}_{setting}"
        _, _, explicit_pool = experiment(name, triples, train, test, dois)
        scores, result = load_model(name, 42, explicit_pool or pool, queries, graph_sha)
        if name == "depth_3":
            rows = reference
        else:
            rows, _ = evaluate(
                "compgcn",
                42,
                ranks(scores),
                explicit_pool or pool,
                queries,
                gold,
                result,
            )
        for row in rows:
            details.append(dict(experiment=mode, setting=setting, **row))
        macro = rows[-1]
        summaries.append(
            dict(
                experiment=mode,
                setting=setting,
                train_mofs=result["train_mofs"],
                train_dois=result["train_dois"],
                train_synthesis_edges=result["train_synthesis_edges"],
                optimizer_steps=result["optimizer_steps"],
                candidate_pool=result["candidate_pool"],
                test_edges=macro["test_edges"],
                scored_edges=macro["scored_edges"],
                coverage=macro["coverage"],
                **{metric: macro[metric] for metric in METRICS},
            )
        )
    dict_rows("ablation_summary.csv", summaries)
    dict_rows("ablation_per_relation.csv", details)
    subsets = training_subsets(dois, train)
    write_csv(
        RESULTS / "training_subsets.csv",
        ("mof_id", "doi", "first_training_size"),
        (
            (head, dois[head], next(size for size in SIZES if head in subsets[size]))
            for head in sorted(train)
        ),
    )


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    split, _, _, train, test = load_split()
    rows = {row["mof_id"]: row for row in split}
    dois = {head: row["doi"].lower() for head, row in rows.items()}
    queries = sorted(test)
    graph_file = FINAL_GRAPH / "triples.tsv"
    graph_sha = digest(graph_file)
    triples = read_edges(graph_file)
    old = synthesis_labels(read_edges(BASE_GRAPH / "triples.tsv"))
    new = synthesis_labels(triples)
    labels = {
        row["id"]: row["label"]
        for graph in (BASE_GRAPH, FINAL_GRAPH)
        for row in read_csv(graph / "nodes.csv")
    }
    labels.update(
        {
            row["tail_id"]: row["label"]
            for row in read_csv(FINAL_GRAPH / "medium_labels.csv")
        }
    )
    pool = export_candidates(old, new, train, test, labels)
    gold = {
        head: {
            relation: {tail for rel, tail in new[head] if rel == relation}
            for relation in RELATIONS
        }
        for head in queries
    }
    write_csv(
        RESULTS / "test_synthesis.tsv",
        None,
        (
            (head, rel, tail)
            for head in queries
            for rel in RELATIONS
            for tail in sorted(gold[head][rel])
        ),
        "\t",
    )
    write_csv(
        RESULTS / "queries.csv",
        ("row_index", "mof_id", "refcode", "doi"),
        ((i, h, rows[h]["refcode"], dois[h]) for i, h in enumerate(queries)),
    )
    depth3, _, _ = experiment("depth_3", triples, train, test, dois)
    with threadpool_limits(limits=1):
        frequency, votes, _, _, _, _ = kernel_scores(
            depth3, new, train, queries, pool, rows
        )
    write_csv(
        RESULTS / "candidates.csv",
        ("relation", "column_index", "tail_id", "label", "training_mofs"),
        (
            (rel, col, tail, labels[tail], int(frequency[rel][0, col]))
            for rel in RELATIONS
            for col, tail in enumerate(pool[rel])
        ),
    )
    np.savez_compressed(RESULTS / "frequency_scores.npz", **frequency)
    np.savez_compressed(RESULTS / "kernel3_scores.npz", **votes)
    configs = {
        ("frequency", None): (frequency, ranks(frequency), None),
        ("kernel3", None): (
            votes,
            {
                rel: np.argsort(rank_order(votes[rel], frequency[rel]), axis=1)
                for rel in RELATIONS
            },
            None,
        ),
    }
    for seed in SEEDS:
        scores, result = load_model("depth_3", seed, pool, queries, graph_sha)
        configs["compgcn", seed] = (scores, ranks(scores), result)
    runs, main_rows, tall = {}, {}, []
    for (name, seed), (scores, positions, reference) in configs.items():
        summary, filtered = evaluate(
            name, seed, positions, pool, queries, gold, reference
        )
        main_rows[name, seed] = summary
        tall.extend(summary)
        runs[name, seed] = scores, positions, filtered
    dict_rows("per_relation.csv", tall)
    bars = error_bars(tall)
    paired_intervals(
        runs, queries, rows, gold, {name: run[2] for name, run in runs.items()}
    )
    export_ablations(
        triples, train, test, dois, graph_sha, queries, pool, gold, main_rows
    )
    with (FINAL_GRAPH / "source_steps.jsonl").open(encoding="utf-8") as stream:
        source = {record["mof_id"]: record for record in map(json.loads, stream)}
    export_mixtures(runs, source, queries, rows, pool, labels, frequency)
    case_rows = export_rankings(runs, pool, queries, gold, rows, labels)
    with output_text("test_source_steps.jsonl.gz") as stream:
        for head in queries:
            record = source[head]
            record["final_truth"] = {
                rel: [
                    {"tail_id": tail, "label": labels[tail]}
                    for tail in sorted(gold[head][rel])
                ]
                for rel in RELATIONS
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_json(
        RESULTS / "cases.json",
        [
            dict(
                source[head],
                rankings={
                    f"{model}/{relation}": result
                    for (model, relation), result in case_rows[head].items()
                },
            )
            for head in sorted(case_rows)
        ],
    )
    from plot_exp1205 import plot

    plot(RESULTS, bars, tall)
    tracked = sorted(
        path
        for path in RESULTS.rglob("*")
        if path.is_file()
        and path.suffix not in (".pt", ".npy")
        and path.name != "manifest.json"
    )
    write_json(
        RESULTS / "manifest.json",
        dict(
            graph_version=FINAL_GRAPH.name,
            graph_sha256=graph_sha,
            graph_manifest_sha256=digest(FINAL_GRAPH / "manifest.json"),
            train_mofs=len(train),
            train_dois=len({dois[h] for h in train}),
            test_mofs=len(test),
            test_dois=len({dois[h] for h in test}),
            seeds=SEEDS,
            common_min_training_mofs=COMMON_MIN,
            bootstrap_seed=BOOTSTRAP_SEED,
            bootstrap_draws=BOOTSTRAP_DRAWS,
            code_sha256={
                name: digest(FINAL_GRAPH.parents[2] / "src" / name)
                for name in (
                    "run_exp1205.py",
                    "export_exp1205.py",
                    "plot_exp1205.py",
                    "refine_mof_models.py",
                    "mof_structure_spectrum.py",
                    "train_path_ranker.py",
                )
            },
            files={str(path.relative_to(RESULTS)): digest(path) for path in tracked},
        ),
    )


if __name__ == "__main__":
    main()
