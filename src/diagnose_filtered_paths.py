"""Compare frequency, kernel votes and learned paths on the filtered DOI benchmark."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_filtered_doi import FILTERED_GRAPH, RESULT_DIR, load_split
from train_compgcn_pytorch import MODES, TARGET_RELATIONS, read_triples
from train_path_ranker import PathFeatures, evaluate, fit_scores, rank_order, synthesis_labels


def diagnose_relation(relation):
    with threadpool_limits(limits=1):
        rows, fit, validation, train, test = load_split()
        triples = read_triples(FILTERED_GRAPH / 'triples.tsv')
        context = {edge for edge in triples if edge[1] in MODES['SP']}
        labels = synthesis_labels(triples)
        dois = {row['mof_id']: row['doi'].strip().lower() for row in rows}
        builder = PathFeatures(context, train | test, labels, dois)
        fitting = builder.extract(fit, fit, True, relation, all_inventory=False)
        tuning = builder.extract(validation, fit, True, relation, all_inventory=False)
        testing = builder.extract(test, train, True, relation, all_inventory=False)
        learned, details = fit_scores(fitting, tuning, testing)
        heads, tails, gold, features, _ = testing
        freq = features['prior.training_mof_count']
        votes = features['hasKernel.top50_weighted_votes']
        assert not features['hasPaper.supporting_mofs'].any()
        assert np.all(freq == freq[0])
        result = {}
        for name, scores in [('frequency', freq), ('kernel', votes), ('joint', learned)]:
            # Frequency serves as an explicit fallback for unsupported or tied candidates.
            result[name] = evaluate(gold, scores, freq)
            winners = rank_order(scores, freq)[:, 0]
            result[name]['distinct_top1'] = len(set(winners))
        rng = np.random.default_rng(42)
        shuffled = [evaluate(gold, votes[rng.permutation(len(heads))], freq)['mrr'] for _ in range(5)]
        result['kernel_shuffled_query_mean_mrr'] = mean(shuffled)
        result['true_edges_with_positive_kernel_vote'] = int((gold & (votes > 0)).sum())
        result['train_edges'] = int(freq[0].sum())
        result['train_candidates'] = len(tails)
        result['train_candidates_seen_once'] = int((freq[0] == 1).sum())
        result['train_candidates_seen_at_most_3'] = int((freq[0] <= 3).sum())
        result['fit'] = details
        return relation, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        relations = {}
        for rel, result in pool.map(diagnose_relation, TARGET_RELATIONS):
            relations[rel] = result
            print(rel, {name: round(result[name]['mrr'], 4) for name in ('frequency','kernel','joint')}, flush=True)
    macro = {name: {metric: mean(result[name][metric] for result in relations.values())
                    for metric in ('mrr', 'hits_at_1', 'hits_at_3', 'hits_at_10')}
             for name in ('frequency', 'kernel', 'joint')}
    (RESULT_DIR / 'path_diagnosis.json').write_text(json.dumps({'macro': macro, 'relations': relations}, indent=2) + '\n')
    print(macro)
