"""Canonical input and result locations for L2M3-LP."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"
L2M3_DATA = DATA / "l2m3"
GRAPH_DATA = DATA / "graph"
GRAPH = GRAPH_DATA / "graph_7160"
SPLITS = DATA / "splits"
DOI_GROUPED_SPLIT = SPLITS / "ablation_splits.csv"
PAPER_OVERLAP_SPLIT = SPLITS / "ablation_splits_paper_overlap.csv"
OUTPUT = PROJECT_ROOT / "output"
RESULTS = OUTPUT / "result"
RUNS = OUTPUT / "runs"
BENCHMARK = RESULTS / "benchmark"


def resolve_split_file(value):
    """Accept a project path or the basename of a bundled split."""
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path
    return SPLITS / path
