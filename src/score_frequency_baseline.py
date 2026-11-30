"""Evaluate per-relation training-frequency ranking on the held-out MOFs."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from project_paths import DOI_GROUPED_SPLIT, GRAPH, RUNS
from train_compgcn_pytorch import TARGET_RELATIONS, read_csv, read_triples


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size',choices=('3000','6000'),required=True)
    args=parser.parse_args()
    split=read_csv(DOI_GROUPED_SPLIT)
    train_col='train_3000' if args.size=='3000' else 'train_6000'
    train={r['mof_id'] for r in split if r[train_col]}
    test={r['mof_id'] for r in split if r['test_1160']}
    triples=read_triples(GRAPH/'triples.tsv')
    frequencies=defaultdict(Counter)
    test_edges=defaultdict(lambda:defaultdict(set))
    for head,relation,tail in triples:
        if relation not in TARGET_RELATIONS:continue
        if head in train:frequencies[relation][tail]+=1
        elif head in test:test_edges[relation][head].add(tail)
    results=[]
    for relation in TARGET_RELATIONS:
        freq=frequencies[relation]
        ranked=sorted(freq, key=lambda tail:(-freq[tail],tail))
        pos_index={tail:i for i,tail in enumerate(ranked)}
        total=sum(len(tails) for tails in test_edges[relation].values())
        covered=[]
        for head,tails in test_edges[relation].items():
            covered.extend((head,tail) for tail in tails if tail in pos_index)
        ranks=[]
        for head,tail in covered:
            other_truths={item for item in test_edges[relation][head] if item in pos_index and item!=tail}
            rank=1+sum(freq[x]>freq[tail] or (freq[x]==freq[tail] and x<tail) for x in ranked if x not in other_truths)
            ranks.append(rank)
        if ranks:
            results.append({
                'relation':relation,'train_edges':sum(freq.values()),
                'candidate_tails':len(ranked),'test_edges':total,'covered_edges':len(ranks),
                'coverage':len(ranks)/max(1,total),
                'mrr':sum(1/r for r in ranks)/len(ranks),
                'hits1':sum(r<=1 for r in ranks)/len(ranks),
                'hits3':sum(r<=3 for r in ranks)/len(ranks),
                'hits10':sum(r<=10 for r in ranks)/len(ranks),
            })
    output={'size':int(args.size),'macro_mrr':sum(r['mrr'] for r in results)/len(results),'relations':results}
    path=RUNS/f'frequency_baseline_{args.size}.json'
    path.write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(output,indent=2))

if __name__=='__main__':main()
