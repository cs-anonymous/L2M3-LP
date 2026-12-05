"""Train and save the models for the corrected 1205 DOI benchmark."""

import argparse
import json
import platform
from collections import defaultdict

import torch

from benchmark_filtered_doi import RESULT_DIR, load_split
from build_exp1205 import FINAL_GRAPH, digest, write_json
from compare_compgcn_kernels import kernel_input
from compare_compgcn_training_sizes import SIZES, TAIL_TYPES, training_subsets
from mof_structure_spectrum import prepare
from refine_mof_models import run
from train_compgcn_pytorch import MODES, TARGET_RELATIONS, read_csv, read_triples


RESULTS = RESULT_DIR / "exp1205"
REFERENCE = RESULT_DIR / "compgcn_kernel_ablation" / "depth_3" / "compgcn_seed42.json"
SEEDS = (42, 43, 44)


def experiment(name, triples, train, test, dois):
    mode, setting = name.split("_")
    depth = int(setting) if mode == "depth" else 3
    subset = train
    candidates = None
    triples = kernel_input(triples, train | test, depth)
    if mode == "size":
        subset = training_subsets(dois, train)[int(setting)]
        tails_by_type = defaultdict(list)
        for node in read_csv(FINAL_GRAPH / "nodes.csv"):
            tails_by_type[node["type"]].append(node["id"])
        candidates = {r: sorted(tails_by_type[TAIL_TYPES[r]]) for r in TARGET_RELATIONS}
        triples = [
            (h, r, t)
            for h, r, t in triples
            if (h in subset or h in test) and r in MODES["SP"] | set(TARGET_RELATIONS)
        ]
    return triples, subset, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--experiment",
        choices=("depth_1", "depth_2", "depth_3", *(f"size_{size}" for size in SIZES)),
        required=True,
    )
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.experiment != "depth_3" and args.seed != 42:
        parser.error("Kernel-depth and scale comparisons use seed 42")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")

    split, _, _, train, test = load_split()
    dois = {row["mof_id"]: row["doi"].lower() for row in split}
    reference = json.loads(REFERENCE.read_text())
    config = reference["config"]
    epochs = reference["trace"][-1]["epoch"]
    graph_file = FINAL_GRAPH / "triples.tsv"
    graph_sha = digest(graph_file)
    manifest = json.loads((FINAL_GRAPH / "manifest.json").read_text())
    assert (
        manifest["files"][str(graph_file.relative_to(FINAL_GRAPH.parents[2]))]
        == graph_sha
    )
    triples, subset, candidates = experiment(
        args.experiment, read_triples(graph_file), train, test, dois
    )
    output = RESULTS / args.experiment
    output.mkdir(parents=True, exist_ok=True)
    spectrum_file = output / f"spectrum{config['power']}.npy"
    spectrum_metadata = output / "spectrum.json"
    spectrum = (
        json.loads(spectrum_metadata.read_text()) if spectrum_metadata.is_file() else {}
    )
    if (
        spectrum.get("graph_sha256") != graph_sha
        or not spectrum_file.is_file()
        or spectrum.get("sha256") != digest(spectrum_file)
    ):
        prepare(
            torch.device(args.device),
            output,
            triples=triples,
            heads=train | test,
            powers=(config["power"],),
            seed=42,
        )
        write_json(
            spectrum_metadata,
            dict(
                graph_sha256=graph_sha,
                experiment=args.experiment,
                seed=42,
                sha256=digest(spectrum_file),
            ),
        )
    spectrum = json.loads(spectrum_metadata.read_text())
    assert spectrum["graph_sha256"] == graph_sha and spectrum["sha256"] == digest(
        spectrum_file
    )
    if args.prepare_only:
        return
    result_path = output / f"compgcn_seed{args.seed}.json"
    score_file = output / f"compgcn_seed{args.seed}_scores.npz"
    if result_path.is_file() and score_file.is_file():
        previous = json.loads(result_path.read_text())
        if previous["graph_sha256"] == graph_sha and previous[
            "scores_sha256"
        ] == digest(score_file):
            print(f"Verified existing {result_path}", flush=True)
            return
    print(
        f"{args.experiment} seed={args.seed} train={len(subset)} ({args.device})",
        flush=True,
    )
    result = run(
        "compgcn",
        config,
        args.device,
        args.seed,
        epochs,
        triples=triples,
        output=output,
        training_mofs=subset,
        candidates=candidates,
    )
    result.update(
        graph_version=manifest["version"],
        graph_sha256=graph_sha,
        experiment=args.experiment,
        scores_sha256=digest(score_file),
        spectrum=spectrum,
        device=str(args.device),
        torch_version=torch.__version__,
        python_version=platform.python_version(),
        parent_configuration_sha256=digest(REFERENCE),
        train_mofs=len(subset),
        test_mofs=len(test),
        train_dois=len({dois[head] for head in subset}),
        test_dois=len({dois[head] for head in test}),
        train_synthesis_edges=sum(
            h in subset and r in TARGET_RELATIONS for h, r, _ in triples
        ),
        optimizer_steps=epochs
        * ((len(subset) + config["batch"] - 1) // config["batch"]),
        candidate_pool="graph_tail_type"
        if candidates is not None
        else "per_relation_training_tails",
    )
    write_json(result_path, result)


if __name__ == "__main__":
    main()
