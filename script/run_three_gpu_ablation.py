"""Run validation-selected MOFKG-LP CompGCN models on three GPUs."""

import argparse
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "src" / "train_compgcn_pytorch.py"
AVAILABLE_MODES = {"N", "S", "P", "SP"}
LOG_LOCK = threading.Lock()


def run_command(command, log):
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["OMP_NUM_THREADS"] = "1"
    with log.open("a", encoding="utf-8") as output:
        output.write("$ " + " ".join(map(str, command)) + "\n")
        output.flush()
        subprocess.run(
            list(map(str, command)), check=True, stdout=output,
            stderr=subprocess.STDOUT, env=environment, cwd=ROOT,
        )


def run_mode(device, mode, args):
    run_dir = ROOT / "output" / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    log = run_dir / f"{mode}{tag_suffix}_gpu{device}.log"
    if log.exists():
        log.unlink()
    summaries = []
    for size in (3000, 6000):
        tune_name = f"{mode}_{size}{tag_suffix}_select_seed{args.seed}"
        tune_result = run_dir / f"{tune_name}.json"
        run_command([
            sys.executable, "-u", TRAINER,
            "--mode", mode, "--size", size, "--phase", "select",
            "--device", f"cuda:{device}",
            "--max-epochs", args.max_epochs, "--patience", args.patience,
            "--negatives", args.negatives, "--seed", args.seed,
            "--split-file", args.split_file, "--run-tag", args.run_tag,
        ], log)
        selected = json.loads(tune_result.read_text(encoding="utf-8"))
        final_name = f"{mode}_{size}{tag_suffix}_final_seed{args.seed}"
        run_command([
            sys.executable, "-u", TRAINER,
            "--mode", mode, "--size", size, "--phase", "final",
            "--device", f"cuda:{device}", "--epochs", selected["best_epoch"],
            "--negatives", args.negatives, "--seed", args.seed,
            "--split-file", args.split_file, "--run-tag", args.run_tag,
        ], log)
        test_result = json.loads(
            (run_dir / f"{final_name}.test.json").read_text(encoding="utf-8")
        )
        summaries.append({
            "mode": mode,
            "gpu": device,
            "size": size,
            **selected,
            "test_macro_mrr": test_result["test_macro_mrr"],
            "test_metrics": test_result["metrics"],
            "test_checkpoint": f"{final_name}.pt",
        })
        summary_path = run_dir / f"ablation{tag_suffix}_seed{args.seed}.json"
        with LOG_LOCK:
            existing = []
            if summary_path.exists():
                existing = json.loads(summary_path.read_text(encoding="utf-8"))
            existing = [
                row for row in existing
                if not (row["mode"] == mode and row["size"] == size)
            ]
            existing.extend(summaries[-1:])
            summary_path.write_text(
                json.dumps(sorted(existing, key=lambda row: (row["mode"], row["size"])),
                           indent=2) + "\n",
                encoding="utf-8",
            )
        print(
            f"{mode} GPU {device} MOF{size} finished "
            f"at epoch {selected['best_epoch']} with "
            f"test macro-MRR {test_result['test_macro_mrr']:.4f}",
            flush=True,
        )
    return summaries


def run_modes_on_device(device, modes, args):
    results = []
    for mode in modes:
        results.extend(run_mode(device, mode, args))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--negatives", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--devices", default="0,1,2")
    parser.add_argument("--modes", default="S,P,SP")
    parser.add_argument("--split-file", type=Path,
                        default=ROOT / "data" / "splits" / "ablation_splits_paper_overlap.csv")
    parser.add_argument("--run-tag", default="")
    args = parser.parse_args()
    args.split_file = args.split_file.resolve()
    devices = [int(value) for value in args.devices.split(",")]
    modes = args.modes.split(",")
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("GPU device IDs must be non-empty and unique")
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= AVAILABLE_MODES:
        raise ValueError(f"Choose unique modes from {sorted(AVAILABLE_MODES)}")
    import torch
    if not torch.cuda.is_available() or max(devices) >= torch.cuda.device_count():
        raise RuntimeError("A requested CUDA device is unavailable")

    mode_groups = [[] for _ in devices]
    for index, mode in enumerate(modes):
        mode_groups[index % len(devices)].append(mode)
    results = []
    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = {
            executor.submit(run_modes_on_device, device, group, args): device
            for device, group in zip(devices, mode_groups)
        }
        for future in as_completed(futures):
            results.extend(future.result())
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
