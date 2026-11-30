"""Derive element pairs and local atomic environments from one periodic CIF."""
import hashlib
import json
import warnings

from ase import __version__
from ase.data import covalent_radii
from ase.io import read
from ase.neighborlist import neighbor_list

SOURCE = f"L2M3 CIF / ASE {__version__} / covalent radii × 1.15"


def atom_kernel(number):
    return f"K1{number:02d}"


def derive_structure(task):
    mof, path = task
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="crystal system.*")
        atoms = read(path, format="cif")
    numbers = atoms.numbers
    if not len(numbers) or not atoms.pbc.all() or atoms.cell.volume <= 0:
        raise ValueError(f"Invalid periodic structure for {mof}")
    centers, targets, distances = neighbor_list("ijd", atoms, 1.15 * covalent_radii[numbers])
    # Different periodic images of the same site contribute separate neighbors.
    pairs = [(int(i), int(j)) for i, j, d in zip(centers, targets, distances) if d >= 0.4]
    adjacency = [[] for _ in atoms]
    edges = set()
    nodes = {}
    for i, j in pairs:
        adjacency[i].append(j)
        pair = tuple(sorted((int(numbers[i]), int(numbers[j]))))
        bond = f"B1{pair[0]:02d}{pair[1]:02d}"
        nodes[bond] = pair
        edges.add((mof, "hasBond", bond))
        for number in pair:
            edges.add((bond, "hasKernel", atom_kernel(number)))

    kernels = [atom_kernel(n) for n in numbers]
    for level in (2, 3):
        next_kernels = []
        for i, neighbors in enumerate(adjacency):
            center = kernels[i]
            children = tuple(sorted(kernels[j] for j in neighbors))
            signature = json.dumps((center, children), separators=(",", ":"))
            kernel = f"K{level}g" + hashlib.sha256(signature.encode()).hexdigest()[:9]
            definition = (center, children)
            if nodes.setdefault(kernel, definition) != definition:
                raise ValueError(f"Kernel ID collision for {kernel}")
            edges.add((mof, "hasKernel", kernel))
            for child in set(children) | {center}:
                edges.add((kernel, "subKernel", child))
            next_kernels.append(kernel)
        kernels = next_kernels
    return mof, sorted(edges), nodes, len(numbers), len(pairs)
