"""Filter the MOF7160 DOI benchmark before evaluating synthesis links."""

import csv
from collections import defaultdict

from build_publication import csv_rows
from project_paths import GRAPH, OUTPUT

FILTERED_GRAPH = OUTPUT / "data_audit" / "graph_7160_filtered"


def neighbors(edges, relation, by_tail=False, heads=None):
    result = defaultdict(set)
    for head, name, tail in edges:
        if name == relation and (heads is None or head in heads):
            key, value = (tail, head) if by_tail else (head, tail)
            result[key].add(value)
    return result


def drop_nodes(edges, removed):
    return [(h, r, t) for h, r, t in edges if h not in removed and t not in removed]


def filter_graph(node_file, edge_file, filter_publication=False):
    nodes = csv_rows(GRAPH / node_file)
    with (GRAPH / edge_file).open(encoding="utf-8") as stream:
        edges = [tuple(row) for row in csv.reader(stream, delimiter="\t")]
    mofs = {head for head, _, _ in edges if head.startswith("M0")}
    kernel_support = neighbors(edges, "hasKernel", by_tail=True, heads=mofs)
    rare_kernels = {
        row["id"]
        for row in nodes
        if row["type"] == "Kernel"
        and row["id"].startswith(("K2", "K3"))
        and len(kernel_support.get(row["id"], ())) < 2
    }
    edges = drop_nodes(edges, rare_kernels)
    if filter_publication:
        authors = neighbors(edges, "hasAuthor", by_tail=True)
        edges = drop_nodes(
            edges, {author for author, papers in authors.items() if len(papers) < 2}
        )
        papers = neighbors(edges, "hasPaper", by_tail=True)
        edges = drop_nodes(
            edges, {paper for paper, materials in papers.items() if len(materials) < 2}
        )
    endpoints = {node for h, _, t in edges for node in (h, t)}
    assert mofs <= endpoints
    filtered = [row for row in nodes if row["id"] in endpoints]
    missing = endpoints - {row["id"] for row in filtered}
    assert all(
        not filter_publication and node.startswith(("M0", "K1")) for node in missing
    )
    with (FILTERED_GRAPH / node_file).open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(nodes[0]))
        writer.writeheader()
        writer.writerows(filtered)
    with (FILTERED_GRAPH / edge_file).open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(edges)


if __name__ == "__main__":
    FILTERED_GRAPH.mkdir(parents=True, exist_ok=True)
    filter_graph("nodes.csv", "triples.tsv", filter_publication=True)
    filter_graph("structure_input_nodes.csv", "structure_input_edges.tsv")
