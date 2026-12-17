"""Topology-aware reconstruction of an oxDNA frame as an approximate PDB."""

import numpy as np

from oxdna.util.oxdna_io import read_configuration


_OXDNA_TO_ANGSTROM = 8.518
_PHOSPHODIESTER_LENGTH = 1.60
_MAX_REPAIR_ITERATIONS = 5000
_REPAIR_TOLERANCE = 0.005
_SUGAR_BONDS = (
    ("C1'", "O4'"),
    ("O4'", "C4'"),
    ("C4'", "C3'"),
    ("C3'", "C2'"),
    ("C2'", "C1'"),
    ("C4'", "C5'"),
    ("C5'", "O5'"),
    ("C3'", "O3'"),
    ("O5'", "P"),
    ("P", "OP1"),
    ("P", "OP2"),
    ("P", "O1P"),
    ("P", "O2P"),
)
_SUGAR_HYDROGEN_PARENTS = {
    "H1'": "C1'",
    "H2'": "C2'",
    "H2''": "C2'",
    "1H2'": "C2'",
    "2H2'": "C2'",
    "H3'": "C3'",
    "H4'": "C4'",
    "H5'": "C5'",
    "H5''": "C5'",
    "1H5'": "C5'",
    "2H5'": "C5'",
    "HO3'": "O3'",
    "HO5'": "O5'",
}
_RESIDUE_BASES = {
    "A": "A", "DA": "A", "ADE": "A",
    "C": "C", "DC": "C", "CYT": "C",
    "G": "G", "DG": "G", "GUA": "G",
    "T": "T", "DT": "T", "THY": "T",
}


def _residue_base(residue):
    name = residue.resname.strip().upper()
    if name not in _RESIDUE_BASES:
        raise ValueError(f"unsupported nucleotide residue name: {name}")
    return _RESIDUE_BASES[name]


def _ordered_pdb_strands(structure, topology):
    chains = list(structure[0].get_chains())
    strands = list(topology["strands"].values())
    if len(chains) != len(strands):
        raise ValueError(
            f"PDB contains {len(chains)} strands, topology contains {len(strands)}"
        )

    ordered = []
    for chain, particle_ids in zip(chains, strands):
        residues = list(chain.get_residues())
        if len(residues) != len(particle_ids):
            raise ValueError(
                f"PDB chain {chain.id} has {len(residues)} residues, "
                f"topology strand has {len(particle_ids)} nucleotides"
            )
        expected = [str(topology["base"][particle_id]) for particle_id in particle_ids]
        observed = [_residue_base(residue) for residue in residues]
        if observed == expected:
            pass
        elif observed[::-1] == expected:
            residues.reverse()
            chain.child_list.reverse()
        else:
            raise ValueError(
                f"PDB chain {chain.id} sequence does not match its topology strand"
            )
        if any(
            int(topology["n3"][left]) != right
            for left, right in zip(particle_ids, particle_ids[1:])
        ):
            raise ValueError(f"topology strand {chain.id} is not ordered along its n3 links")
        ordered.append((residues, particle_ids))
    return ordered


def _unwrap_strand(residues, particle_ids, configuration, box):
    centers = configuration[np.asarray(particle_ids, dtype=int), :3]
    unwrapped = centers.copy()
    for index in range(1, len(centers)):
        displacement = centers[index] - centers[index - 1]
        displacement -= box * np.rint(displacement / box)
        unwrapped[index] = unwrapped[index - 1] + displacement

    shifts = (unwrapped - centers) * _OXDNA_TO_ANGSTROM
    for residue, shift in zip(residues, shifts):
        for atom in residue.get_atoms():
            atom.coord = atom.coord + shift


def _backbone_constraints(residues):
    atoms = []
    atom_lookup = {}
    movable = []

    for residue_index, residue in enumerate(residues):
        for atom in residue.get_atoms():
            name = atom.get_name().replace("*", "'")
            if name in {"C1'", "O4'", "C4'", "C3'", "C2'", "C5'", "O5'", "O3'", "P",
                        "OP1", "OP2", "O1P", "O2P", "N1", "N9"}:
                atom_lookup[(residue_index, name)] = len(atoms)
                atoms.append(atom)
                movable.append(name not in {"N1", "N9"})

    coordinates = np.asarray([atom.coord for atom in atoms], dtype=float)
    movable = np.asarray(movable, dtype=bool)
    constraints = []

    def add_constraint(left, right, length=None):
        left_index = atom_lookup.get(left)
        right_index = atom_lookup.get(right)
        if left_index is None or right_index is None:
            return
        if length is None:
            length = float(np.linalg.norm(coordinates[right_index] - coordinates[left_index]))
        constraints.append((left_index, right_index, float(length)))

    for residue_index, residue in enumerate(residues):
        names = {atom.get_name().replace("*", "'") for atom in residue.get_atoms()}
        for left, right in _SUGAR_BONDS:
            if left in names and right in names:
                add_constraint((residue_index, left), (residue_index, right))
        base_nitrogen = "N9" if "N9" in names else "N1" if "N1" in names else None
        if base_nitrogen is not None and "C1'" in names:
            add_constraint((residue_index, "C1'"), (residue_index, base_nitrogen))

    for residue_index in range(len(residues) - 1):
        add_constraint(
            (residue_index, "O3'"),
            (residue_index + 1, "P"),
            _PHOSPHODIESTER_LENGTH,
        )

    return atoms, coordinates, movable, constraints, atom_lookup


def _repair_strand_backbone(residues):
    atoms, coordinates, movable, constraints, atom_lookup = _backbone_constraints(residues)
    old_coordinates = coordinates.copy()

    for _ in range(_MAX_REPAIR_ITERATIONS):
        maximum_error = 0.0
        for left, right, target in constraints:
            displacement = coordinates[right] - coordinates[left]
            distance = float(np.linalg.norm(displacement))
            if distance < 1e-10:
                continue
            error = distance - target
            maximum_error = max(maximum_error, abs(error))
            if abs(error) <= _REPAIR_TOLERANCE:
                continue
            left_weight = float(movable[left])
            right_weight = float(movable[right])
            weight = left_weight + right_weight
            if not weight:
                continue
            correction = error * displacement / distance
            coordinates[left] += correction * (left_weight / weight)
            coordinates[right] -= correction * (right_weight / weight)
        if maximum_error <= _REPAIR_TOLERANCE:
            break
    else:
        raise ValueError(
            f"could not close topology-linked PDB backbone; "
            f"maximum bond error is {maximum_error:.3f} A"
        )

    for atom, coordinate in zip(atoms, coordinates):
        atom.coord = coordinate

    for residue_index, residue in enumerate(residues):
        for atom in residue.get_atoms():
            parent_name = _SUGAR_HYDROGEN_PARENTS.get(atom.get_name().replace("*", "'"))
            parent_index = atom_lookup.get((residue_index, parent_name)) if parent_name else None
            if parent_index is not None:
                displacement = coordinates[parent_index] - old_coordinates[parent_index]
                atom.coord = atom.coord + displacement


def reconstruct_fusion_pdb(structure, topology, configuration_path):
    """Unwrap topology strands and repair P-O3' links in a template-based PDB.

    Base atoms remain fixed. The resulting PDB is a connected coarse-grained
    frame reconstruction, not an equilibrated all-atom model.
    """
    box, configuration = read_configuration(configuration_path)
    if box.shape != (3,) or not np.all(np.isfinite(box)) or np.any(box <= 0):
        raise ValueError("configuration has an invalid periodic box")
    if configuration.ndim != 2 or configuration.shape[1] < 9:
        raise ValueError("configuration has an invalid nucleotide frame array")

    for residues, particle_ids in _ordered_pdb_strands(structure, topology):
        _unwrap_strand(residues, particle_ids, configuration, box)
        _repair_strand_backbone(residues)