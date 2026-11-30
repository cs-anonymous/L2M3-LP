"""Create a random-MOF split that tests within-paper synthesis transfer."""

import csv
import random
from collections import Counter
from pathlib import Path

from project_paths import GRAPH, GRAPH_DATA, PAPER_OVERLAP_SPLIT
SEED=2026

def read(name):
    with name.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def take(items,count,rng):
    items=list(items)
    rng.shuffle(items)
    chosen=set(items[:count])
    if len(chosen)!=count: raise ValueError("Not enough unique MOFs")
    return chosen

def main():
    records=read(GRAPH_DATA / "csd_records.csv")
    graph={r["id"] for r in read(GRAPH / "nodes.csv") if r["type"]=="MOF"}
    records=[r for r in records if r["mof_id"] in graph]
    if len(records)!=7160: raise ValueError(len(records))
    mof_ids=[r["mof_id"] for r in records]
    rng=random.Random(SEED)
    test=take(mof_ids,1160,rng)
    remaining=set(mof_ids)-test
    train3000=take(remaining,3000,random.Random(SEED+1))
    train6000=remaining
    validation=take(train6000-train3000,600,random.Random(SEED+2))
    train6000fit=train6000-validation
    by_mof={r["mof_id"]:r for r in records}
    rows=[]
    for mof in sorted(mof_ids):
        row=by_mof[mof]
        rows.append({
            "mof_id":mof,"refcode":row["refcode"],"doi":row["doi"],
            "test_1160":"test" if mof in test else "",
            "train_6000":"train" if mof in train6000 else "",
            "train_3000":"train" if mof in train3000 else "",
            "validation_600":"validation" if mof in validation else "",
            "train_6000_fit":"train" if mof in train6000fit else "",
            "test_doi_group":"mixed" if row["doi"] in {by_mof[m]["doi"] for m in test} and row["doi"] in {by_mof[m]["doi"] for m in train6000} else "",
            "train_3000_doi_group":"",
        })
    with PAPER_OVERLAP_SPLIT.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
    test_dois=Counter(by_mof[m]["doi"] for m in test)
    train_dois=Counter(by_mof[m]["doi"] for m in train6000)
    overlapping=set(test_dois)&set(train_dois)
    print({
        "test_mofs":len(test),"train_mofs":len(train6000),
        "train3000_mofs":len(train3000),"validation_mofs":len(validation),
        "test_dois":len(test_dois),"train_dois":len(train_dois),
        "overlapping_dois":len(overlapping),
        "test_mofs_with_train_doi_sibling":sum(test_dois[d] for d in overlapping),
        "test_mofs_without_train_doi_sibling":sum(1 for m in test if by_mof[m]["doi"] not in overlapping),
    })

if __name__=="__main__":main()
