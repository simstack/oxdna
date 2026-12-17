"""Template-based all-atom DNA geometry for aligned strands."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Residue import Residue


_TEMPLATE_PATH = (Path(__file__).resolve().parents[2] / "taxcoxDNA" / "util" / "tacoxDNA" / "src" /
                  "dd12_na.pdb")
_BASE_NAMES = {"A": "DA", "C": "DC", "G": "DG", "T": "DT"}
_PHOSPHATE_ATOMS = frozenset(("P", "O1P", "O2P", "OP1", "OP2"))
_STEP_ATOMS = (
    "P", "O1P", "O2P", "O5'", "C5'", "C4'", "O4'", "C1'", "C2'", "C3'", "O3'",
)
_SUGAR_ATOMS = ("C1'", "C2'", "C3'", "C4'", "O4'")


def _is_base_atom(atom):
    return "'" not in atom.name and atom.name not in _PHOSPHATE_ATOMS


def _element(atom):
    element = atom.element.strip().upper()
    if element and element != "X":
        return element
    return next((letter for letter in atom.name if letter.isalpha()), "").upper()


def _fit_transform(moving, fixed):
    moving_center = moving.mean(axis=0)
    fixed_center = fixed.mean(axis=0)
    covariance = (moving - moving_center).T @ (fixed - fixed_center)
    left, _, right = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(left @ right)
    rotation = left @ correction @ right
    translation = fixed_center - moving_center @ rotation
    transform = np.eye(4)
    transform[:3, :3] = rotation.T
    transform[:3, 3] = translation
    return transform, rotation


def _transform_coordinates(coordinates, transform):
    return coordinates @ transform[:3, :3].T + transform[:3, 3]


def _coordinates(residue, names):
    return np.asarray([residue[name].coord for name in names], dtype=float)


@lru_cache(maxsize=1)
def _template():
    if not _TEMPLATE_PATH.is_file():
        raise FileNotFoundError(f"all-atom DNA template not found: {_TEMPLATE_PATH}")
    structure = PDBParser(QUIET=True).get_structure("dna_template", str(_TEMPLATE_PATH))
    chains = {chain.id: chain for chain in structure[0]}
    if not {"A", "B"}.issubset(chains):
        raise ValueError("all-atom DNA template must contain chains A and B")
    base_prototypes = {}
    step_transforms = {}
    for chain_id in ("A", "B"):
        residues = list(chains[chain_id])
        for residue in residues:
            base = residue.resname[1:2]
            if base in _BASE_NAMES and base not in base_prototypes and all(
                    atom_name in residue for atom_name in _SUGAR_ATOMS):
                base_prototypes[base] = residue
        source, target = residues[1], residues[2]
        atom_names = [name for name in _STEP_ATOMS if name in source and name in target]
        if len(atom_names) < 6:
            raise ValueError("all-atom DNA template has incomplete backbone geometry")
        step_transforms[chain_id] = _fit_transform(
            _coordinates(source, atom_names), _coordinates(target, atom_names),
        )[0]
    if set(base_prototypes) != set(_BASE_NAMES):
        raise ValueError("all-atom DNA template must provide A, C, G, and T residues")
    return chains, base_prototypes, step_transforms


def _make_atom(source, coordinates, serial_number):
    element = _element(source)
    atom = Atom(source.name, np.asarray(coordinates, dtype=float), source.get_bfactor(),
                source.get_occupancy(), source.get_altloc(), source.get_fullname(), serial_number,
                element=element)
    atom.element = element
    return atom


def _base_coordinates(prototype, target_residue):
    transform, _ = _fit_transform(
        _coordinates(prototype, _SUGAR_ATOMS), _coordinates(target_residue, _SUGAR_ATOMS),
    )
    return [(atom, _transform_coordinates(atom.coord[None, :], transform)[0])
            for atom in prototype if _is_base_atom(atom)]


def _terminal_hydrogen(source_residue, target_residue, atom_name, anchor_name):
    _, rotation = _fit_transform(
        _coordinates(source_residue, _SUGAR_ATOMS), _coordinates(target_residue, _SUGAR_ATOMS),
    )
    return (source_residue[atom_name].coord - source_residue[anchor_name].coord) @ rotation


def phosphate_coordinate(residue):
    """Return a real or virtual phosphate position for coarse-grained consumers."""
    if "P" in residue:
        return np.asarray(residue["P"].coord, dtype=float)
    virtual_phosphate = residue.xtra.get("virtual_P")
    if virtual_phosphate is not None:
        return np.asarray(virtual_phosphate, dtype=float)
    if "O5'" in residue and "C5'" in residue:
        o5 = np.asarray(residue["O5'"].coord, dtype=float)
        c5 = np.asarray(residue["C5'"].coord, dtype=float)
        direction = o5 - c5
        magnitude = float(np.linalg.norm(direction))
        if magnitude > 1e-8:
            return o5 + direction * (1.6 / magnitude)
    raise ValueError(f"residue {residue.id[1]} has no phosphate or phosphate-position anchors")


def build_atomistic_strand(sequence, chain_id, axis_positions, template_side, serial_number):
    """Build a full-atom strand by propagating an ideal template nucleotide."""
    sequence = sequence.upper()
    invalid = sorted(set(sequence) - set(_BASE_NAMES))
    if invalid:
        raise ValueError("all-atom DNA construction requires unambiguous A, C, G, and T bases; "
                         f"unsupported bases: {''.join(invalid)}")
    if len(sequence) != len(axis_positions):
        raise ValueError("one helix-axis position is required for every DNA residue")

    chains, base_prototypes, step_transforms = _template()
    template_chain = chains[template_side]
    seed = template_chain.child_list[1]
    seed_position = 1 if template_side == "A" else len(template_chain) - 2
    transform = step_transforms[template_side]
    target_chain = Chain(chain_id)

    for sequence_index, (base, axis_position) in enumerate(zip(sequence, axis_positions)):
        if template_side == "A":
            step_count = int(axis_position) - seed_position
        else:
            step_count = seed_position - int(axis_position)
        residue_transform = np.linalg.matrix_power(transform, step_count)
        residue = Residue((" ", sequence_index + 1, " "), _BASE_NAMES[base], " ")
        if sequence_index == 0 and "P" in seed:
            residue.xtra["virtual_P"] = _transform_coordinates(
                seed["P"].coord[None, :], residue_transform,
            )[0]
        transformed_backbone = []
        for atom in seed:
            if _is_base_atom(atom):
                continue
            if sequence_index == 0 and atom.name in _PHOSPHATE_ATOMS:
                continue
            coordinates = _transform_coordinates(atom.coord[None, :], residue_transform)[0]
            transformed_backbone.append((atom, coordinates))
        for atom, coordinates in transformed_backbone:
            residue.add(_make_atom(atom, coordinates, serial_number))
            serial_number += 1
        for atom, coordinates in _base_coordinates(base_prototypes[base], residue):
            residue.add(_make_atom(atom, coordinates, serial_number))
            serial_number += 1

        if sequence_index == 0:
            terminal_source = template_chain.child_list[0]
            target_o5 = residue["O5'"].coord
            offset = _terminal_hydrogen(terminal_source, residue, "HO5'", "O5'")
            residue.add(_make_atom(terminal_source["HO5'"], target_o5 + offset, serial_number))
            serial_number += 1
        if sequence_index == len(sequence) - 1:
            terminal_source = template_chain.child_list[-1]
            target_o3 = residue["O3'"].coord
            offset = _terminal_hydrogen(terminal_source, residue, "HO3'", "O3'")
            residue.add(_make_atom(terminal_source["HO3'"], target_o3 + offset, serial_number))
            serial_number += 1
        target_chain.add(residue)
    return target_chain, serial_number


def relieve_mismatch_base_clashes(residue_a, residue_b):
    """Rotate noncanonical base rings around their glycosidic bonds to reduce clashes."""
    base_atoms_a = [atom for atom in residue_a if _is_base_atom(atom)]
    base_atoms_b = [atom for atom in residue_b if _is_base_atom(atom)]
    heavy_a = [atom for atom in base_atoms_a if _element(atom) != "H"]
    heavy_b = [atom for atom in base_atoms_b if _element(atom) != "H"]
    if not heavy_a or not heavy_b:
        return

    def axis(residue):
        nitrogen = "N9" if residue.resname in ("DA", "DG") else "N1"
        origin = residue["C1'"].coord
        vector = residue[nitrogen].coord - origin
        return origin, vector / np.linalg.norm(vector)

    def rotate(atoms, angle, line):
        origin, direction = line
        coordinates = np.asarray([atom.coord for atom in atoms])
        relative = coordinates - origin
        cosine, sine = np.cos(angle), np.sin(angle)
        return (origin + relative * cosine + np.cross(direction, relative) * sine +
                np.outer(relative @ direction, direction) * (1 - cosine))

    def clash_score(coordinates_a, coordinates_b):
        elements_a = [_element(atom) for atom in heavy_a]
        elements_b = [_element(atom) for atom in heavy_b]
        radii = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8, "P": 1.8}
        minimum = np.asarray([[radii.get(a, 1.7) + radii.get(b, 1.7)
                               for b in elements_b] for a in elements_a])
        distances = np.linalg.norm(coordinates_a[:, None, :] - coordinates_b[None, :, :], axis=2)
        return float(np.square(np.maximum(minimum - distances, 0.0)).sum())

    line_a, line_b = axis(residue_a), axis(residue_b)
    angles = np.arange(-np.pi, np.pi, np.pi / 6)
    best = None
    for angle_a in angles:
        rotated_a = rotate(base_atoms_a, angle_a, line_a)
        heavy_coordinates_a = rotated_a[[base_atoms_a.index(atom) for atom in heavy_a]]
        for angle_b in angles:
            rotated_b = rotate(base_atoms_b, angle_b, line_b)
            heavy_coordinates_b = rotated_b[[base_atoms_b.index(atom) for atom in heavy_b]]
            candidate = (clash_score(heavy_coordinates_a, heavy_coordinates_b),
                         abs(angle_a) + abs(angle_b), angle_a, angle_b, rotated_a, rotated_b)
            if best is None or candidate[:4] < best[:4]:
                best = candidate
    for atom, coordinates in zip(base_atoms_a, best[4]):
        atom.set_coord(coordinates)
    for atom, coordinates in zip(base_atoms_b, best[5]):
        atom.set_coord(coordinates)