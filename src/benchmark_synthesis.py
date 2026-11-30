"""Score all synthesis relations on matched candidates and export a comparison."""

import argparse
import csv
import gzip
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from audit_kge import score_kge_checkpoint
from audit_link_prediction import score_checkpoint
from project_paths import BENCHMARK, DOI_GROUPED_SPLIT, GRAPH, PAPER_OVERLAP_SPLIT, RUNS
from train_compgcn_pytorch import MODES, TARGET_RELATIONS, read_csv, read_triples, select_synthesis_context
from train_kge import load_experiment
from train_path_ranker import PathFeatures, evaluate, fit_scores, rank_order, synthesis_labels


METHODS = (
    ("frequency", "频率"), ("compgcn", "GNN"), ("conve", "ConvE"), ("complex", "ComplEx"),
    ("kernel_knn", "加权图核近邻"), ("joint_path", "联合路径置信度"),
    ("paper_vote", "同论文投票"), ("path_exists", "三跳存在"), ("path_count", "三跳计数"),
)
RELATIONS = {
    "hasMetal": "金属前驱体", "hasLinker": "有机配体", "hasSolvent": "溶剂",
    "hasMethod": "合成方法", "hasOperation": "操作", "hasOtherPrecursor": "其他前驱体",
    "hasTemperatureRange": "温度区间", "hasTimeRange": "时间区间",
}
SPLIT_MODES = {
    "mof": (PAPER_OVERLAP_SPLIT, "paper_overlap"),
    "doi": (DOI_GROUPED_SPLIT, "doi_grouped"),
}


def path_predictions(split_file, relation, exclude_own_doi):
    with threadpool_limits(limits=1):
        context, triples, fit, validation, train, test = load_experiment(split_file)
        labels = synthesis_labels(triples)
        dois = {row["mof_id"]: row["doi"].strip().lower() for row in read_csv(split_file)}
        builder = PathFeatures(context, train | test, labels, dois)
        fit_data = builder.extract(fit, fit, exclude_own_doi, relation, all_inventory=False)
        validation_data = builder.extract(validation, fit, exclude_own_doi, relation, all_inventory=False)
        test_data = builder.extract(test, train, exclude_own_doi, relation, all_inventory=False)
        scores, detail = fit_scores(fit_data, validation_data, test_data)
        heads, tails, gold, features, _ = test_data
        path_count = features["hasKernel.shared_witnesses"]
        return {
            "heads": heads, "tails": tails, "gold": gold, "path_model": detail,
            "scores": {
                "frequency": features["prior.training_mof_count"],
                "kernel_knn": features["hasKernel.top50_weighted_votes"],
                "joint_path": scores, "paper_vote": features["hasPaper.supporting_mofs"],
                "path_exists": (path_count > 0).astype(np.float32), "path_count": path_count,
            },
        }


def neural_predictions(split_file, tag, triples, train, heads, candidates, device):
    structures = read_triples(GRAPH / "structure_input_edges.tsv")
    publication = [edge for edge in triples if edge[1] in MODES["P"]]
    nodes = {row["id"]: row for row in read_csv(GRAPH / "nodes.csv")}
    nodes.update({row["id"]: row for row in read_csv(GRAPH / "structure_input_nodes.csv")})
    synthesis = select_synthesis_context(triples, train)
    gnn_tag = f"{tag}_synthesis_context"
    # The GNN benchmark uses the corrected three-layer checkpoint.
    compgcn = score_checkpoint(
        "SP", 6000, gnn_tag, train, heads, read_csv(split_file), publication,
        structures, nodes, synthesis, candidates, device,
    )
    torch.set_float32_matmul_precision("high")
    return {
        "compgcn": compgcn,
        **{kind: score_kge_checkpoint(kind, tag, heads, candidates, device)
           for kind in ("conve", "complex")},
    }


def write_comparison(path, relations, macro):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("指标", *(label for _, label in METHODS)))
        labels = (("mrr", "MRR"), ("hits_at_1", "Hits@1"), ("hits_at_3", "Hits@3"),
                  ("hits_at_10", "Hits@10"))
        for metric, label in labels:
            writer.writerow((f"宏平均 {label}", *(macro[method][metric] for method, _ in METHODS)))
        for metric, label in labels:
            for relation in TARGET_RELATIONS:
                writer.writerow((f"{RELATIONS[relation]} {label}", *(
                    relations[relation]["methods"][method][metric] for method, _ in METHODS
                )))
        for relation in TARGET_RELATIONS:
            writer.writerow((f"{RELATIONS[relation]}候选覆盖率", *(
                relations[relation]["candidate_coverage"] for _ in METHODS
            )))


def benchmark(split, jobs, device, out, top_k):
    split_file, tag = SPLIT_MODES[split]
    _, triples, _, _, train, test = load_experiment(split_file)
    heads = sorted(test)
    labels = synthesis_labels(triples)
    candidates = {
        relation: sorted({tail for mof in train for r, tail in labels[mof] if r == relation})
        for relation in TARGET_RELATIONS
    }
    # Use spawn so CPU workers can coexist with the parent's CUDA context.
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {
            pool.submit(path_predictions, split_file, relation, split == "doi"): relation
            for relation in TARGET_RELATIONS
        }
        neural = neural_predictions(split_file, tag, triples, train, heads, candidates, device)
        print(f"{split}: all three neural checkpoints scored", flush=True)
        path_results = {}
        for future in as_completed(futures):
            relation = futures[future]
            path_results[relation] = future.result()
            print(f"{split}: {relation} path scores ready", flush=True)

    entities = {row["id"]: row["label"] for row in read_csv(GRAPH / "nodes.csv")}
    out.mkdir(parents=True, exist_ok=True)
    relation_metrics, path_models = {}, {}
    with gzip.open(out / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "relation", "mof_id", "rank", "tail_id", "label", "score"))
        for relation in TARGET_RELATIONS:
            result = path_results[relation]
            tails = candidates[relation]
            if result["heads"] != heads or result["tails"] != tails:
                raise ValueError(f"Candidate or query mismatch for {relation}")
            gold = result["gold"]
            positives = sum(r == relation for mof in test for r, _ in labels[mof])
            covered = int(gold.sum())
            method_scores = {**result["scores"], **{method: x[relation] for method, x in neural.items()}}
            frequency = method_scores["frequency"]
            metrics = {}
            for method, _ in METHODS:
                scores = method_scores[method]
                if scores.shape != gold.shape or not np.isfinite(scores).all():
                    raise ValueError(f"Invalid score matrix for {method} {relation}")
                metrics[method] = evaluate(gold, scores, frequency)
                orders = rank_order(scores, frequency)[:, :top_k]
                for row, head in enumerate(heads):
                    for rank, pos in enumerate(orders[row], 1):
                        tail = tails[pos]
                        writer.writerow((method, relation, head, rank, tail, entities[tail], float(scores[row, pos])))
            relation_metrics[relation] = {
                "candidate_tails": len(tails), "observed_edges": positives, "covered_edges": covered,
                "candidate_coverage": covered / positives, "methods": metrics,
            }
            path_models[relation] = result["path_model"]
    macro = {
        method: {key: float(np.mean([row["methods"][method][key] for row in relation_metrics.values()]))
                 for key in ("mrr", "hits_at_1", "hits_at_3", "hits_at_10")}
        for method, _ in METHODS
    }
    dois = {row["mof_id"]: row["doi"].strip().lower() for row in read_csv(split_file)}
    training_dois = {dois[mof] for mof in train}
    result = {
        "split": split, "split_file": split_file.name, "training_mofs": len(train),
        "test_mofs": len(test), "test_mofs_with_train_doi": sum(dois[mof] in training_dois for mof in test),
        "methods": dict(METHODS), "macro": macro, "relations": relation_metrics,
        "checkpoints": {
            "compgcn": f"SP_6000_{tag}_synthesis_context_final_seed42.pt",
            **{kind: f"{kind}_6000_{tag}_seed42.pt" for kind in ("conve", "complex")},
        },
    }
    (out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "path_models.json").write_text(json.dumps(path_models, indent=2) + "\n", encoding="utf-8")
    write_comparison(out / "comparison.csv", relation_metrics, macro)
    print(json.dumps({key: value["mrr"] for key, value in macro.items()}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLIT_MODES, default="mof")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    if args.jobs < 1 or args.top_k < 1:
        parser.error("Use at least one worker and a positive top-k")
    tag = SPLIT_MODES[args.split][1]
    checkpoints = [f"SP_6000_{tag}_synthesis_context_final_seed42.pt",
                   *(f"{kind}_6000_{tag}_seed42.pt" for kind in ("conve", "complex"))]
    absent = [name for name in checkpoints if not (RUNS / name).is_file()]
    if absent:
        parser.error(f"Missing benchmark checkpoints in {RUNS}: {', '.join(absent)}")
    torch.set_num_threads(2)
    benchmark(args.split, args.jobs, torch.device(args.device), args.output or BENCHMARK / args.split, args.top_k)


if __name__ == "__main__":
    main()
