"""Mine context bridges and learn synthesis rankings from their grounded evidence."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_kge import load_experiment
from project_paths import GRAPH, PAPER_OVERLAP_SPLIT, RUNS
from train_compgcn_pytorch import TARGET_RELATIONS, read_csv


SOLVENT = "hasSolvent"
KERNEL_PATHS = ("hasKernel", "hasKernel/subKernel")
ROLE_BRIDGES = ("hasKernel", "hasPaper")
TOP_K = 50
BLOCK_SIZE = 256


def incidence(rows, columns):
    row_ids, column_ids = [], []
    for index, values in enumerate(rows):
        for value in values:
            if value in columns:
                row_ids.append(index)
                column_ids.append(columns[value])
    return csr_matrix(
        (np.ones(len(row_ids), dtype=np.float32), (row_ids, column_ids)),
        shape=(len(rows), len(columns)),
    )


def mine_bridges(context_edges, mofs):
    """Group forward context paths of length one or two by relation sequence."""
    outgoing = defaultdict(lambda: defaultdict(set))
    for head, relation, tail in context_edges:
        outgoing[head][relation].add(tail)
    endpoints = defaultdict(lambda: defaultdict(set))
    for mof in mofs:
        for relation, pivots in outgoing[mof].items():
            endpoints[relation][mof].update(pivots)
            for pivot in pivots:
                for next_relation, tails in outgoing.get(pivot, {}).items():
                    endpoints[f"{relation}/{next_relation}"][mof].update(tails)
    return dict(sorted(endpoints.items()))


def synthesis_labels(triples):
    labels = defaultdict(set)
    for head, relation, tail in triples:
        if relation in TARGET_RELATIONS:
            labels[head].add((relation, tail))
    return labels


def molecular_features(path_rows, mofs, use_similarity):
    columns = {
        key: index
        for index, key in enumerate(sorted({key for values in path_rows.values() for key in values}))
    }
    binary = incidence([path_rows.get(mof, ()) for mof in mofs], columns)
    if not use_similarity:
        return binary, None, None
    count = np.asarray(binary.sum(axis=0)).ravel()
    idf = 1 + np.log((1 + len(mofs)) / (1 + count))
    weighted = binary.multiply(np.sqrt(idf).astype(np.float32)).tocsr()
    total = np.asarray(weighted.power(2).sum(axis=1)).ravel()
    return binary, weighted, total


def divide(numerator, denominator):
    return np.divide(
        numerator, denominator, out=np.zeros_like(numerator, dtype=np.float32),
        where=denominator > 0,
    )


def nearest_features(similarity, target_labels, source_doi):
    """Summarize distinct supporting neighbors and their best and total similarities."""
    best = np.argsort(-similarity, axis=1, kind="stable")[:, :TOP_K]
    weights = np.take_along_axis(similarity, best, axis=1)
    shape = (len(best), target_labels.shape[1])
    total, maximum, neighbors, dois = (np.zeros(shape, dtype=np.float32) for _ in range(4))
    weight_with_label = np.zeros((len(best), 1), dtype=np.float32)
    for row, (sources, scores) in enumerate(zip(best, weights)):
        evidence = defaultdict(set)
        for source, score in zip(sources, scores):
            if score <= 0:
                break
            columns = target_labels.indices[target_labels.indptr[source]:target_labels.indptr[source + 1]]
            if len(columns):
                weight_with_label[row, 0] += score
            total[row, columns] += score
            maximum[row, columns] = np.maximum(maximum[row, columns], score)
            neighbors[row, columns] += 1
            for column in columns:
                evidence[column].add(source_doi[source])
        for column, papers in evidence.items():
            dois[row, column] = len(papers)
    return {
        "top50_weighted_votes": total,
        "top50_best_similarity": maximum,
        "top50_distinct_mofs": neighbors,
        "top50_distinct_dois": dois,
        "top50_weighted_vote_share": divide(total, weight_with_label),
    }


def unary_kernel_features(queries, sources, labels, counts, totals, allowed, prior):
    """Estimate candidate prevalence conditional on a concrete kernel, masking query labels."""
    values = {
        name: np.zeros(prior.shape, dtype=np.float32)
        for name in ("matching_pivots", "max_observed_support", "best_smoothed_rate")
    }
    for row in range(queries.shape[0]):
        pivots = queries.indices[queries.indptr[row]:queries.indptr[row + 1]]
        if not len(pivots):
            continue
        positive = counts[pivots].toarray()
        available = totals[pivots].copy()
        for source in np.flatnonzero(~allowed[row]):
            source_pivots = sources.indices[sources.indptr[source]:sources.indptr[source + 1]]
            label_cols = labels.indices[labels.indptr[source]:labels.indptr[source + 1]]
            if not len(label_cols):
                continue
            _, positions, _ = np.intersect1d(pivots, source_pivots, return_indices=True)
            positive[np.ix_(positions, label_cols)] -= 1
            available[positions] -= 1
        observed = positive > 0
        # Shrink sparse kernel-specific rates toward the available training frequency.
        rate = (positive + 5 * prior[row]) / (available[:, None] + 5)
        values["matching_pivots"][row] = observed.sum(axis=0)
        values["max_observed_support"][row] = positive.max(axis=0)
        values["best_smoothed_rate"][row] = (observed * rate).max(axis=0)
    return values


def record_inventory(inventory, bridge, role, votes, truth):
    predicted = votes > 0
    key = (bridge, role)
    counts = inventory[key]
    counts["predictions"] += int(np.count_nonzero(predicted))
    counts["observed_hits"] += int(np.count_nonzero(predicted & truth))
    counts["eligible_observed_edges"] += int(np.count_nonzero(truth))


class PathFeatures:
    def __init__(self, context, mofs, labels, dois):
        self.mofs = sorted(mofs)
        self.index = {mof: index for index, mof in enumerate(self.mofs)}
        self.labels = labels
        self.doi = np.array([dois[mof] for mof in self.mofs])
        self.bridges = mine_bridges(context, self.mofs)
        self.matrices = {
            path: molecular_features(endpoints, self.mofs, path in KERNEL_PATHS)
            for path, endpoints in self.bridges.items()
        }

    def extract(self, queries, support, exclude_own_doi, target=SOLVENT, all_inventory=True):
        queries, support = sorted(queries), sorted(support)
        query_index = np.array([self.index[mof] for mof in queries])
        source_index = np.array([self.index[mof] for mof in support])
        source_doi = self.doi[source_index]
        candidates = sorted({
            label for mof in support for label in self.labels[mof]
            if all_inventory or label[0] == target
        })
        candidate_index = {label: index for index, label in enumerate(candidates)}
        label_matrix = incidence([self.labels[mof] for mof in support], candidate_index)
        label_transpose = label_matrix.T.tocsr()
        gold = incidence([self.labels[mof] for mof in queries], candidate_index)
        by_relation = {
            relation: [i for i, (r, _) in enumerate(candidates) if r == relation]
            for relation in (TARGET_RELATIONS if all_inventory else (target,))
        }
        target_cols = by_relation[target]
        tails = [candidates[i][1] for i in target_cols]
        target_labels = label_matrix[:, target_cols].tocsr()
        target_transpose = target_labels.T.tocsr()
        source_has_label = (target_labels.getnnz(axis=1) > 0).astype(np.float32)
        source_kernels = self.matrices["hasKernel"][0][source_index]
        kernel_label_counts = (source_kernels.T @ target_labels).tocsr()
        kernel_totals = source_kernels.T @ source_has_label
        target_index = {tail: index for index, tail in enumerate(tails)}
        cross = {}
        for role in TARGET_RELATIONS:
            if role == target:
                continue
            other_labels = [
                {tail for r, tail in self.labels[mof] if r == role and tail in target_index}
                for mof in support
            ]
            if any(other_labels):
                cross[role] = incidence(other_labels, target_index).T.tocsr()
        arrays = {}
        inventory = defaultdict(lambda: defaultdict(int))

        def save(name, matrix):
            if name not in arrays:
                arrays[name] = np.empty((len(queries), len(tails)), dtype=np.float32)
            arrays[name][batch] = matrix

        for start in range(0, len(queries), BLOCK_SIZE):
            batch = slice(start, start + BLOCK_SIZE)
            query_rows = query_index[batch]
            if exclude_own_doi:
                allowed = self.doi[query_rows, None] != source_doi[None, :]
            else:
                allowed = query_rows[:, None] != source_index[None, :]
            batch_gold = gold[batch].toarray() > 0
            frequency = (target_transpose @ allowed.astype(np.float32).T).T
            save("prior.training_mof_count", frequency)
            prior = divide(frequency, (allowed @ source_has_label)[:, None])
            query_kernels = self.matrices["hasKernel"][0][query_rows]
            unary = unary_kernel_features(
                query_kernels, source_kernels, target_labels, kernel_label_counts,
                kernel_totals, allowed, prior,
            )
            for name, values in unary.items():
                save(f"hasKernel.unary_{name}", values)

            for path, (binary, weighted, total) in self.matrices.items():
                shared = (binary[query_rows] @ binary[source_index].T).toarray()
                shared[~allowed] = 0
                reachable = (shared > 0).astype(np.float32)
                votes = (label_transpose @ reachable.T).T
                for relation, columns in by_relation.items():
                    record_inventory(inventory, path, relation, votes[:, columns], batch_gold[:, columns])

                target_votes = votes[:, target_cols]
                save(f"{path}.supporting_mofs", target_votes)
                save(f"{path}.shared_witnesses", (target_transpose @ shared.T).T)
                available = (reachable @ source_has_label)[:, None]
                save(f"{path}.support_share", divide(target_votes, available))

                if path in ROLE_BRIDGES:
                    for role, matrix in cross.items():
                        if matrix.nnz:
                            count = (matrix @ reachable.T).T
                            name = f"{path}>{role}"
                            save(f"{name}.supporting_mofs", count)
                            record_inventory(inventory, name, target, count, batch_gold[:, target_cols])

                if weighted is not None:
                    intersection = (weighted[query_rows] @ weighted[source_index].T).toarray()
                    union = total[query_rows, None] + total[None, source_index] - intersection
                    similarity = divide(intersection, union)
                    similarity[~allowed] = 0
                    for name, values in nearest_features(similarity, target_labels, source_doi).items():
                        save(f"{path}.{name}", values)

        return queries, tails, gold[:, target_cols].toarray() > 0, arrays, inventory


def rank_order(scores, frequency):
    cols = np.arange(scores.shape[1])
    return np.lexsort((np.broadcast_to(cols, scores.shape), -frequency, -scores), axis=1)


def evaluate(gold, scores, frequency):
    ranks = np.argsort(rank_order(scores, frequency), axis=1)
    rr = []
    for row in np.flatnonzero(gold.any(axis=1)):
        relevant_ranks = np.sort(ranks[row, gold[row]])
        filtered = relevant_ranks + 1 - np.arange(len(relevant_ranks))
        rr.extend((1 / filtered).tolist())
    rr = np.asarray(rr)
    return {"mrr": float(rr.mean()), "covered_edges": len(rr), **{
        f"hits_at_{k}": float(np.mean(rr >= 1 / k)) for k in (1, 3, 10)
    }}


def model_inputs(extracted, names, indices=None):
    _, _, gold, arrays, _ = extracted
    size = gold.size if indices is None else len(indices)
    inputs = np.zeros((size, len(names)), dtype=np.float32)
    for column, name in enumerate(names):
        if name in arrays:
            feature = arrays[name].ravel()
            inputs[:, column] = np.log1p(feature if indices is None else feature[indices])
    return inputs


def training_pairs(gold, eligible, max_negatives=96):
    """Keep all positives and sample negatives with inverse-probability weights."""
    rng = np.random.default_rng(42)
    indices, weights = [], []
    for row in np.flatnonzero((gold & eligible).any(axis=1)):
        positives = np.flatnonzero(gold[row] & eligible[row])
        negatives = np.flatnonzero(~gold[row] & eligible[row])
        offset = row * gold.shape[1]
        size = min(max_negatives, len(negatives))
        sample = rng.choice(negatives, size, replace=False) if size < len(negatives) else negatives
        indices.extend(offset + np.concatenate((positives, sample)))
        weights.extend([1.0] * len(positives))
        if size:
            weights.extend([len(negatives) / size] * size)
    return np.asarray(indices, dtype=np.int64), np.asarray(weights, dtype=np.float32)


def fit_logistic(features, gold, weights, regularization):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=regularization, max_iter=400))
    model.fit(features, gold, standardscaler__sample_weight=weights,
              logisticregression__sample_weight=weights)
    return model


def fit_scores(train, validation, test):
    all_names = list(train[3])
    train_gold, val_gold, test_gold = train[2], validation[2], test[2]
    train_freq = train[3]["prior.training_mof_count"]
    val_freq = validation[3]["prior.training_mof_count"]
    test_freq = test[3]["prior.training_mof_count"]
    sample, train_weights = training_pairs(train_gold, train_freq > 0)
    search = []
    for include_unary in (False, True):
        names = [name for name in all_names if include_unary or ".unary_" not in name]
        train_x = model_inputs(train, names, sample)
        val_x = model_inputs(validation, names)
        for regularization in (0.001, 0.01, 0.1):
            model = fit_logistic(train_x, train_gold.ravel()[sample], train_weights, regularization)
            predictions = model.predict_proba(val_x)[:, 1].reshape(val_gold.shape)
            metric = evaluate(val_gold, predictions, val_freq)
            search.append((metric["mrr"], include_unary, regularization))
    _, include_unary, selected = max(search, key=lambda row: (row[0], not row[1], -row[2]))
    names = [name for name in all_names if include_unary or ".unary_" not in name]
    validation_sample, validation_weights = training_pairs(val_gold, val_freq > 0)
    train_x = model_inputs(train, names, sample)
    val_x = model_inputs(validation, names, validation_sample)
    test_x = model_inputs(test, names)
    model = fit_logistic(
        np.concatenate((train_x, val_x)),
        np.concatenate((train_gold.ravel()[sample], val_gold.ravel()[validation_sample])),
        np.concatenate((train_weights, validation_weights)), selected,
    )
    scores = model.predict_proba(test_x)[:, 1].reshape(test_gold.shape)
    details = {
        "validation_search": [
            {"include_unary": unary, "c": c, "mrr": mrr} for mrr, unary, c in search
        ],
        "selected_unary": include_unary,
        "selected_c": selected,
        "fitting_candidate_pairs": int(len(sample) + len(validation_sample)),
        "feature_weights_on_standardized_log1p_features": dict(zip(names, model[-1].coef_[0].tolist())),
        "feature_centers": dict(zip(names, model[0].mean_.tolist())),
        "feature_scales": dict(zip(names, model[0].scale_.tolist())),
        "intercept": model[-1].intercept_[0].item(),
        "test_frequency": evaluate(test_gold, test_freq, test_freq),
        "test_top50_kernel": evaluate(test_gold, test[3]["hasKernel.top50_weighted_votes"], test_freq),
        "test_learned": evaluate(test_gold, scores, test_freq),
    }
    return scores, details


def write_results(output, tag, test_set, scores, result, inventories, names, candidate_labels):
    (output / f"path_ranker_{tag}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8",
    )
    with (output / f"path_inventory_{tag}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("phase", "bridge", "target_relation", "candidates_with_path",
                         "observed_hits", "eligible_observed_edges", "coverage", "observed_precision"))
        for phase, inventory in inventories.items():
            for (bridge, target), values in sorted(inventory.items()):
                predictions, hits, known = (values[name] for name in
                                            ("predictions", "observed_hits", "eligible_observed_edges"))
                writer.writerow((phase, bridge, target, predictions, hits, known,
                                 hits / max(known, 1), hits / max(predictions, 1)))
    heads, solvents, _, arrays, _ = test_set
    with (output / f"path_predictions_{tag}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("mof", "rank", "solvent_id", "solvent", "confidence", *names))
        for row, head in enumerate(heads):
            order = np.lexsort((np.arange(len(solvents)), -arrays["prior.training_mof_count"][row], -scores[row]))
            for rank, col in enumerate(order[:10], 1):
                tail = solvents[col]
                writer.writerow((head, rank, tail, candidate_labels[tail], float(scores[row, col]),
                                 *(float(arrays[name][row, col]) if name in arrays else 0 for name in names)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-file", type=Path, default=PAPER_OVERLAP_SPLIT)
    parser.add_argument("--run-tag", required=True)
    args = parser.parse_args()
    context, triples, fit, validation, train, test = load_experiment(args.split_file)
    labels = synthesis_labels(triples)
    dois = {row["mof_id"]: row["doi"].strip().lower() for row in read_csv(args.split_file)}
    strict = {dois[mof] for mof in train}.isdisjoint({dois[mof] for mof in test})
    builder = PathFeatures(context, train | test, labels, dois)
    print("Mined context paths:", ", ".join(builder.bridges), flush=True)
    fit_set = builder.extract(fit, fit, strict)
    print(f"Scored {len(fit)} fitting MOFs with their own labels masked.", flush=True)
    validation_set = builder.extract(validation, fit, strict)
    test_set = builder.extract(test, train, strict)
    scores, model = fit_scores(fit_set, validation_set, test_set)
    eligible_solvent_edges = int(test_set[2].sum())
    result = {
        "split": str(args.split_file),
        "exclude_own_doi": strict,
        "test_mofs": len(test),
        "test_solvent_edges": sum((SOLVENT == relation) for mof in test for relation, _ in labels[mof]),
        "eligible_test_solvent_edges": eligible_solvent_edges,
        "bridge_paths": {path: {"hop_count_with_target_edge": 2 * len(path.split("/")) + 1,
                                "mofs_with_endpoint": len(endpoints)}
                         for path, endpoints in builder.bridges.items()},
        **model,
    }
    output = RUNS
    output.mkdir(parents=True, exist_ok=True)
    node_labels = {row["id"]: row["label"] for row in read_csv(GRAPH / "nodes.csv")}
    inventories = {"fit": fit_set[4], "validation": validation_set[4], "test": test_set[4]}
    write_results(output, args.run_tag, test_set, scores, result, inventories,
                  list(test_set[3]), node_labels)
    print(json.dumps({key: value for key, value in result.items() if key.startswith("test_")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
