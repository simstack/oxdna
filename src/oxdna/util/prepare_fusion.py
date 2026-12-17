"""Join two aligned DNA systems through their longest available sticky end."""

from copy import deepcopy
from itertools import combinations, product

import numpy as np
from Bio.PDB.Model import Model
from Bio.PDB.NeighborSearch import NeighborSearch
from Bio.PDB.Structure import Structure

from oxdna.util.dna_alignment import align_dna_strands, build_dna_structure
from oxdna.util.dna_geometry import build_atomistic_strand, phosphate_coordinate


_COMPLEMENTS = {"A": "T", "T": "A", "C": "G", "G": "C"}
_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
_CLASH_DISTANCE_ANGSTROM = 3.0
_ATOM_CLASH_DISTANCE_ANGSTROM = 2.0
_HYDROGEN_HYDROGEN_CLASH_DISTANCE_ANGSTROM = 1.2
_HYDROGEN_HEAVY_ATOM_CLASH_DISTANCE_ANGSTROM = 1.6
_MAX_CHAIN_DISPLACEMENT_ANGSTROM = 5.0
_MAX_SYSTEM_DISPLACEMENT_ANGSTROM = 20.0
_MAX_CONNECTOR_DISTANCE_CHANGE_ANGSTROM = 2.0
_DISPLACEMENT_STEP_ANGSTROM = 0.5
_ANCHOR_ATOMS = {"P", "C1'", "N1", "N9"}


def _occupied_bases(aligned_pairs, strand_count):
    occupied = [set() for _ in range(strand_count)]
    for pair, (strand_a_index, strand_b_index) in zip(
        aligned_pairs, combinations(range(strand_count), 2)
    ):
        for column in pair.columns:
            if column.is_complementary:
                occupied[strand_a_index].add(column.strand_a_index)
                occupied[strand_b_index].add(column.strand_b_index)
    return occupied


def _longest_connection(strands_a, strands_b, occupied_a, occupied_b):
    best_connection = None
    best_length = 0
    for strand_a_index, strand_a in enumerate(strands_a):
        sequence_a = strand_a.sequence.upper()
        for strand_b_index, strand_b in enumerate(strands_b):
            sequence_b = strand_b.sequence.upper()
            matching_positions = {
                (position_a, position_b)
                for position_a, base_a in enumerate(sequence_a)
                if position_a not in occupied_a[strand_a_index]
                for position_b, base_b in enumerate(sequence_b)
                if position_b not in occupied_b[strand_b_index]
                and _COMPLEMENTS.get(base_a) == base_b
            }
            starts = sorted(
                (position_a, position_b)
                for position_a, position_b in matching_positions
                if (position_a - 1, position_b + 1) not in matching_positions
            )
            for start_a, start_b in starts:
                run = []
                position_a, position_b = start_a, start_b
                while (position_a, position_b) in matching_positions:
                    run.append((position_a, position_b))
                    position_a += 1
                    position_b -= 1
                if len(run) > best_length:
                    best_length = len(run)
                    best_connection = (strand_a_index, strand_b_index, tuple(run))
    return best_connection


def _strand_chain_ids(strand_count, structure):
    chain_ids = {}
    for pair_index, (strand_a_index, strand_b_index) in enumerate(combinations(range(strand_count), 2)):
        chain_a_id = structure[0].child_list[pair_index * 2].id
        chain_b_id = structure[0].child_list[pair_index * 2 + 1].id
        chain_ids.setdefault(strand_a_index, chain_a_id)
        chain_ids.setdefault(strand_b_index, chain_b_id)
    return chain_ids


def _fit_system_to_connection(structure, chain_id, positions, side, reference_chain):
    source_anchors = []
    target_anchors = []
    connection_length = len(positions)

    for connection_index, (position_a, position_b) in enumerate(positions):
        sequence_position = position_a if side == 0 else position_b
        residue = structure[0][chain_id][sequence_position + 1]
        reference_index = connection_index if side == 0 else connection_length - 1 - connection_index
        reference_residue = reference_chain[reference_index + 1]
        nitrogen = "N9" if residue.resname in ("DA", "DG") else "N1"
        source_anchors.extend((phosphate_coordinate(residue), residue["C1'"].get_coord(),
                               residue[nitrogen].get_coord()))
        target_anchors.extend((phosphate_coordinate(reference_residue),
                               reference_residue["C1'"].get_coord(),
                               reference_residue[nitrogen].get_coord()))

    source_anchors = np.asarray(source_anchors, dtype=float)
    target_anchors = np.asarray(target_anchors, dtype=float)
    source_center = source_anchors.mean(axis=0)
    target_center = target_anchors.mean(axis=0)
    covariance = (source_anchors - source_center).T @ (target_anchors - target_center)
    left, _, right = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(left @ right)
    rotation = left @ correction @ right

    for atom in structure.get_atoms():
        atom.set_coord((atom.get_coord() - source_center) @ rotation + target_center)
    for residue in structure.get_residues():
        if "virtual_P" in residue.xtra:
            residue.xtra["virtual_P"] = (residue.xtra["virtual_P"] - source_center) @ rotation + target_center


def _combine_structures(structure_a, structure_b):
    chains_a = list(structure_a[0].child_list)
    chains_b = list(structure_b[0].child_list)
    if len(chains_a) + len(chains_b) > len(_CHAIN_IDS):
        raise ValueError(f"a fused structure can contain at most {len(_CHAIN_IDS)} DNA chains")

    structure = Structure("prepare_fusion")
    model = Model(0, serial_num=1)
    structure.add(model)
    chain_id_map_b = {}
    for chain_index, source_chain in enumerate(chains_a + chains_b):
        chain_id = _CHAIN_IDS[chain_index]
        cloned_chain = deepcopy(source_chain)
        cloned_chain.detach_parent()
        if chain_index >= len(chains_a):
            chain_id_map_b[source_chain.id] = chain_id
        cloned_chain.id = chain_id
        model.add(cloned_chain)
    return structure, chain_id_map_b


def _check_inter_system_clashes(structure, chain_ids_a, chain_ids_b):
    model = structure[0]
    atoms_a = [
        atom
        for chain_id in chain_ids_a
        for atom in model[chain_id].get_atoms()
        if atom.id in _ANCHOR_ATOMS
    ]
    atoms_b = [
        atom
        for chain_id in chain_ids_b
        for atom in model[chain_id].get_atoms()
        if atom.id in _ANCHOR_ATOMS
    ]
    search = NeighborSearch(atoms_b)
    closest_clash = None
    for atom_a in atoms_a:
        for atom_b in search.search(atom_a.get_coord(), _CLASH_DISTANCE_ANGSTROM, level="A"):
            distance = float(np.linalg.norm(atom_a.get_coord() - atom_b.get_coord()))
            if distance < _CLASH_DISTANCE_ANGSTROM and (
                closest_clash is None or distance < closest_clash[0]
            ):
                closest_clash = (distance, atom_a, atom_b)
    if closest_clash is not None:
        distance, atom_a, atom_b = closest_clash
        raise ValueError(
            "inter-system anchor clash: "
            f"chain {atom_a.get_parent().get_parent().id} residue {atom_a.get_parent().id[1]} "
            f"atom {atom_a.id} and chain {atom_b.get_parent().get_parent().id} "
            f"residue {atom_b.get_parent().id[1]} atom {atom_b.id} are "
            f"{distance:.3f} Å apart (minimum allowed {_CLASH_DISTANCE_ANGSTROM:.1f} Å)"
        )


def _check_inter_system_atom_clashes(structure, chain_ids_a, chain_ids_b):
    model = structure[0]
    atoms_a = [atom for chain_id in chain_ids_a for atom in model[chain_id].get_atoms()]
    atoms_b = [atom for chain_id in chain_ids_b for atom in model[chain_id].get_atoms()]
    closest_clash = _closest_atom_clash(atoms_a, atoms_b)
    if closest_clash is not None:
        distance, atom_a, atom_b = closest_clash
        raise ValueError(
            "inter-system atom clash: "
            f"chain {atom_a.get_parent().get_parent().id} residue {atom_a.get_parent().id[1]} "
            f"atom {atom_a.id} and chain {atom_b.get_parent().get_parent().id} "
            f"residue {atom_b.get_parent().id[1]} atom {atom_b.id} are "
            f"{distance:.3f} Å apart (minimum allowed "
            f"{_atom_clash_distance(atom_a, atom_b):.1f} Å)"
        )


def _atom_clash_distance(atom_a, atom_b):
    element_a = atom_a.element.strip().upper()
    element_b = atom_b.element.strip().upper()
    if element_a == element_b == "H":
        return _HYDROGEN_HYDROGEN_CLASH_DISTANCE_ANGSTROM
    if "H" in (element_a, element_b):
        return _HYDROGEN_HEAVY_ATOM_CLASH_DISTANCE_ANGSTROM
    return _ATOM_CLASH_DISTANCE_ANGSTROM


def _closest_atom_clash(atoms_a, atoms_b):
    if not atoms_a or not atoms_b:
        return None
    search = NeighborSearch(atoms_b)
    closest_clash = None
    for atom_a in atoms_a:
        for atom_b in search.search(atom_a.get_coord(), _ATOM_CLASH_DISTANCE_ANGSTROM, level="A"):
            distance = float(np.linalg.norm(atom_a.get_coord() - atom_b.get_coord()))
            if distance < _atom_clash_distance(atom_a, atom_b) and (
                closest_clash is None or distance < closest_clash[0]
            ):
                closest_clash = (distance, atom_a, atom_b)
    return closest_clash


def _inter_system_clash_pairs(structure, chain_ids_a, chain_ids_b):
    model = structure[0]
    clashes = {}
    for minimum_distance, atom_filter in (
        (_ATOM_CLASH_DISTANCE_ANGSTROM, None),
        (_CLASH_DISTANCE_ANGSTROM, _ANCHOR_ATOMS),
    ):
        atoms_a = [
            atom
            for chain_id in chain_ids_a
            for atom in model[chain_id].get_atoms()
            if atom_filter is None or atom.id in atom_filter
        ]
        atoms_b = [
            atom
            for chain_id in chain_ids_b
            for atom in model[chain_id].get_atoms()
            if atom_filter is None or atom.id in atom_filter
        ]
        if not atoms_a or not atoms_b:
            continue
        search = NeighborSearch(atoms_b)
        for atom_a in atoms_a:
            for atom_b in search.search(atom_a.get_coord(), minimum_distance, level="A"):
                distance = float(np.linalg.norm(atom_a.get_coord() - atom_b.get_coord()))
                clash_distance = (
                    _atom_clash_distance(atom_a, atom_b) if atom_filter is None else minimum_distance
                )
                if distance < clash_distance:
                    key = (id(atom_a), id(atom_b))
                    previous = clashes.get(key)
                    if previous is None or clash_distance > previous[3]:
                        clashes[key] = (distance, atom_a, atom_b, clash_distance)
    return list(clashes.values())


def _inter_system_clashes_after_translation(
    structure, chain_ids_a, chain_ids_b, moving_chain_id, translation,
):
    model = structure[0]
    moving_chain_ids = (
        {moving_chain_id} if isinstance(moving_chain_id, str) else set(moving_chain_id)
    )
    moving_on_a = bool(moving_chain_ids.intersection(chain_ids_a))
    moving_side_chain_ids = chain_ids_a if moving_on_a else chain_ids_b
    stationary_chain_ids = chain_ids_b if moving_on_a else chain_ids_a
    clashes = {}
    for minimum_distance, atom_filter in (
        (_ATOM_CLASH_DISTANCE_ANGSTROM, None),
        (_CLASH_DISTANCE_ANGSTROM, _ANCHOR_ATOMS),
    ):
        moving_atoms = [
            atom
            for chain_id in moving_side_chain_ids
            for atom in model[chain_id].get_atoms()
            if atom_filter is None or atom.id in atom_filter
        ]
        stationary_atoms = [
            atom
            for chain_id in stationary_chain_ids
            for atom in model[chain_id].get_atoms()
            if atom_filter is None or atom.id in atom_filter
        ]
        search = NeighborSearch(stationary_atoms)
        for atom in moving_atoms:
            coordinate = atom.get_coord()
            if atom.get_parent().get_parent().id in moving_chain_ids:
                coordinate = coordinate + translation
            for other in search.search(coordinate, minimum_distance, level="A"):
                distance = float(np.linalg.norm(coordinate - other.get_coord()))
                clash_distance = (
                    _atom_clash_distance(atom, other) if atom_filter is None else minimum_distance
                )
                if distance < clash_distance:
                    atom_a, atom_b = (atom, other) if moving_on_a else (other, atom)
                    key = (id(atom_a), id(atom_b))
                    previous = clashes.get(key)
                    if previous is None or clash_distance > previous[3]:
                        clashes[key] = (distance, atom_a, atom_b, clash_distance)
    return list(clashes.values())


def _introduces_intra_system_clash(structure, chain_ids, moving_chain_id, translation):
    model = structure[0]
    stationary_atoms = [
        atom
        for chain_id in chain_ids
        if chain_id != moving_chain_id
        for atom in model[chain_id].get_atoms()
    ]
    stationary_anchors = [atom for atom in stationary_atoms if atom.id in _ANCHOR_ATOMS]
    moving_atoms = list(model[moving_chain_id].get_atoms())
    for moving_group, stationary_group, minimum_distance in (
        (moving_atoms, stationary_atoms, _ATOM_CLASH_DISTANCE_ANGSTROM),
        ([atom for atom in moving_atoms if atom.id in _ANCHOR_ATOMS],
         stationary_anchors, _CLASH_DISTANCE_ANGSTROM),
    ):
        if not stationary_group:
            continue
        search = NeighborSearch(stationary_group)
        for atom in moving_group:
            translated_coordinate = atom.get_coord() + translation
            for other in search.search(translated_coordinate, minimum_distance, level="A"):
                distance = float(np.linalg.norm(translated_coordinate - other.get_coord()))
                original_distance = float(np.linalg.norm(atom.get_coord() - other.get_coord()))
                clash_distance = (
                    _atom_clash_distance(atom, other)
                    if minimum_distance == _ATOM_CLASH_DISTANCE_ANGSTROM
                    else minimum_distance
                )
                if distance < clash_distance and (
                    original_distance >= clash_distance or distance < original_distance - 1e-6
                ):
                    return True
    return False


def _translation_directions(moving_chain_id, clashes):
    directions = []
    seen = set()
    for _, atom_a, atom_b, _ in sorted(clashes, key=lambda clash: clash[0]):
        if atom_a.get_parent().get_parent().id == moving_chain_id:
            direction = atom_a.get_coord() - atom_b.get_coord()
        elif atom_b.get_parent().get_parent().id == moving_chain_id:
            direction = atom_b.get_coord() - atom_a.get_coord()
        else:
            continue
        magnitude = float(np.linalg.norm(direction))
        if magnitude <= 1e-8:
            continue
        direction = direction / magnitude
        key = tuple(np.round(direction, 6))
        if key not in seen:
            seen.add(key)
            directions.append(direction)
        if len(directions) == 8:
            break

    for vector in product((-1.0, 0.0, 1.0), repeat=3):
        nonzero_count = sum(component != 0 for component in vector)
        if nonzero_count not in (1, 3):
            continue
        direction = np.asarray(vector, dtype=float)
        direction /= np.linalg.norm(direction)
        key = tuple(np.round(direction, 6))
        if key not in seen:
            seen.add(key)
            directions.append(direction)
    return directions


def _system_translation_directions(clashes):
    directions = []
    seen = set()
    for _, atom_a, atom_b, _ in sorted(clashes, key=lambda clash: clash[0]):
        direction = atom_b.get_coord() - atom_a.get_coord()
        magnitude = float(np.linalg.norm(direction))
        if magnitude <= 1e-8:
            continue
        direction /= magnitude
        key = tuple(np.round(direction, 6))
        if key not in seen:
            seen.add(key)
            directions.append(direction)

    direction_count = 96
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    for index in range(direction_count):
        z = 1.0 - 2.0 * (index + 0.5) / direction_count
        radius = np.sqrt(1.0 - z * z)
        angle = golden_angle * index
        direction = np.asarray((radius * np.cos(angle), radius * np.sin(angle), z))
        key = tuple(np.round(direction, 6))
        if key not in seen:
            seen.add(key)
            directions.append(direction)
    return directions


def _minimum_translation_for_clashes(clashes, direction):
    required = 0.0
    for distance, atom_a, atom_b, minimum_distance in clashes:
        separation = atom_b.get_coord() - atom_a.get_coord()
        projection = float(np.dot(separation, direction))
        discriminant = projection * projection + minimum_distance * minimum_distance - distance * distance
        root = np.sqrt(max(discriminant, 0.0))
        if projection >= 0.0:
            denominator = root + projection
            displacement = (
                (minimum_distance * minimum_distance - distance * distance) / denominator
                if denominator > 1e-12 else 0.0
            )
        else:
            displacement = -projection + root
        required = max(required, float(displacement))
    return required


def _connector_anchor_distances(structure, connecting_rows, translation=None):
    model = structure[0]
    distances = []
    for row in connecting_rows:
        residue_a = model[row["strand_a_chain"]][row["strand_a_position"]]
        residue_b = model[row["strand_b_chain"]][row["strand_b_position"]]
        nitrogen_a = "N9" if residue_a.resname in ("DA", "DG") else "N1"
        nitrogen_b = "N9" if residue_b.resname in ("DA", "DG") else "N1"
        coordinate_b = residue_b[nitrogen_b].get_coord()
        if translation is not None:
            coordinate_b = coordinate_b + translation
        distances.append(float(np.linalg.norm(residue_a[nitrogen_a].get_coord() - coordinate_b)))
    return distances


def _translate_chain(chain, translation):
    for atom in chain.get_atoms():
        atom.set_coord(atom.get_coord() + translation)
    for residue in chain:
        if "virtual_P" in residue.xtra:
            residue.xtra["virtual_P"] = residue.xtra["virtual_P"] + translation


def prepare_fusion_structure(strands_a, strands_b):
    """Align two DNA systems and join their longest unpaired complementary runs.

    Returns the combined Biopython structure and table rows describing the
    cross-system base pairs. Bases already paired within either input system
    are not eligible for the connection.
    """
    strands_a = list(strands_a)
    strands_b = list(strands_b)
    aligned_a = align_dna_strands(strands_a)
    aligned_b = align_dna_strands(strands_b)
    structure, rows = build_fusion_candidate(strands_a, strands_b, aligned_a, aligned_b)
    validate_fusion_structure(structure, len(aligned_a), rows)
    return structure, rows


def validate_fusion_structure(structure, pair_count_a, connecting_rows=()):
    chain_ids = [chain.id for chain in structure[0].get_chains()]
    first_chain_b = 2 * pair_count_a
    chain_ids_a = chain_ids[:first_chain_b]
    chain_ids_b = chain_ids[first_chain_b:]
    clashes = _inter_system_clash_pairs(structure, chain_ids_a, chain_ids_b)
    if not clashes:
        return

    connector_chain_ids = {
        row[key]
        for row in connecting_rows
        for key in ("strand_a_chain", "strand_b_chain")
    }
    chain_order = {chain_id: index for index, chain_id in enumerate(chain_ids)}
    clash_counts = {}
    for _, atom_a, atom_b, _ in clashes:
        for atom in (atom_a, atom_b):
            chain_id = atom.get_parent().get_parent().id
            clash_counts[chain_id] = clash_counts.get(chain_id, 0) + 1
    candidate_chain_ids = sorted(
        clash_counts,
        key=lambda chain_id: (
            chain_id in connector_chain_ids,
            -clash_counts[chain_id],
            chain_order[chain_id],
        ),
    )

    for moving_chain_id in candidate_chain_ids:
        if any(
            moving_chain_id not in {
                atom.get_parent().get_parent().id for atom in (atom_a, atom_b)
            }
            for _, atom_a, atom_b, _ in clashes
        ):
            continue
        moving_chain = structure[0][moving_chain_id]
        same_system_chain_ids = chain_ids_a if moving_chain_id in chain_ids_a else chain_ids_b
        for direction in _translation_directions(moving_chain_id, clashes):
            for displacement in np.arange(
                _DISPLACEMENT_STEP_ANGSTROM,
                _MAX_CHAIN_DISPLACEMENT_ANGSTROM + _DISPLACEMENT_STEP_ANGSTROM / 2,
                _DISPLACEMENT_STEP_ANGSTROM,
            ):
                translation = direction * displacement
                if _inter_system_clashes_after_translation(
                    structure, chain_ids_a, chain_ids_b, moving_chain_id, translation,
                ):
                    continue
                if _introduces_intra_system_clash(
                    structure, same_system_chain_ids, moving_chain_id, translation,
                ):
                    continue
                _translate_chain(moving_chain, translation)
                _check_inter_system_clashes(structure, chain_ids_a, chain_ids_b)
                _check_inter_system_atom_clashes(structure, chain_ids_a, chain_ids_b)
                return

    if connecting_rows:
        connector_distances = _connector_anchor_distances(structure, connecting_rows)
        moving_chain_ids = set(chain_ids_b)
        step_count = int(_MAX_SYSTEM_DISPLACEMENT_ANGSTROM / _DISPLACEMENT_STEP_ANGSTROM)
        directions = []
        seen_directions = set()
        for row in connecting_rows:
            residue_a = structure[0][row["strand_a_chain"]][row["strand_a_position"]]
            residue_b = structure[0][row["strand_b_chain"]][row["strand_b_position"]]
            nitrogen_a = "N9" if residue_a.resname in ("DA", "DG") else "N1"
            nitrogen_b = "N9" if residue_b.resname in ("DA", "DG") else "N1"
            connector_vector = residue_b[nitrogen_b].get_coord() - residue_a[nitrogen_a].get_coord()
            magnitude = float(np.linalg.norm(connector_vector))
            if magnitude > 1e-8:
                for direction in (-connector_vector / magnitude, connector_vector / magnitude):
                    key = tuple(np.round(direction, 6))
                    if key not in seen_directions:
                        seen_directions.add(key)
                        directions.append(direction)
        for direction in _system_translation_directions(clashes):
            key = tuple(np.round(direction, 6))
            if key not in seen_directions:
                seen_directions.add(key)
                directions.append(direction)

        for direction in directions:
            minimum_displacement = _minimum_translation_for_clashes(clashes, direction)
            first_step = max(1, int(np.ceil(minimum_displacement / _DISPLACEMENT_STEP_ANGSTROM)))
            for step in range(first_step, step_count + 1):
                translation = direction * (step * _DISPLACEMENT_STEP_ANGSTROM)
                translated_distances = _connector_anchor_distances(
                    structure, connecting_rows, translation,
                )
                if any(
                    abs(translated - original) > _MAX_CONNECTOR_DISTANCE_CHANGE_ANGSTROM
                    for translated, original in zip(translated_distances, connector_distances)
                ):
                    continue
                if _inter_system_clashes_after_translation(
                    structure, chain_ids_a, chain_ids_b, moving_chain_ids, translation,
                ):
                    continue
                for moving_chain_id in chain_ids_b:
                    _translate_chain(structure[0][moving_chain_id], translation)
                _check_inter_system_clashes(structure, chain_ids_a, chain_ids_b)
                _check_inter_system_atom_clashes(structure, chain_ids_a, chain_ids_b)
                return

    _check_inter_system_clashes(structure, chain_ids_a, chain_ids_b)
    _check_inter_system_atom_clashes(structure, chain_ids_a, chain_ids_b)


def build_fusion_candidate(strands_a, strands_b, aligned_a, aligned_b):
    """Build a fused structure and connecting rows without checking for clashes."""
    occupied_a = _occupied_bases(aligned_a, len(strands_a))
    occupied_b = _occupied_bases(aligned_b, len(strands_b))
    connection = _longest_connection(strands_a, strands_b, occupied_a, occupied_b)
    if connection is None:
        raise ValueError("the two DNA systems have no available complementary bases")

    strand_a_index, strand_b_index, positions = connection
    structure_a = build_dna_structure(aligned_a)
    structure_b = build_dna_structure(aligned_b)
    chain_ids_a = _strand_chain_ids(len(strands_a), structure_a)
    chain_ids_b = _strand_chain_ids(len(strands_b), structure_b)
    chain_a_id = chain_ids_a[strand_a_index]
    chain_b_id = chain_ids_b[strand_b_index]

    connection_sequence_a = "".join(strands_a[strand_a_index].sequence[position_a].upper()
                                     for position_a, _ in positions)
    connection_sequence_b = "".join(_COMPLEMENTS[base] for base in reversed(connection_sequence_a))
    reference_a, _ = build_atomistic_strand(
        connection_sequence_a, "Y", range(len(positions)), "A", 1,
    )
    reference_b, _ = build_atomistic_strand(
        connection_sequence_b, "Z", [len(positions) - 1 - index for index in range(len(positions))],
        "B", 1,
    )
    _fit_system_to_connection(structure_a, chain_a_id, positions, 0, reference_a)
    _fit_system_to_connection(structure_b, chain_b_id, positions, 1, reference_b)
    structure, chain_id_map_b = _combine_structures(structure_a, structure_b)

    rows = []
    strand_a = strands_a[strand_a_index]
    strand_b = strands_b[strand_b_index]
    for alignment_column, (position_a, position_b) in enumerate(positions, start=1):
        rows.append({
            "pair_index": 0,
            "alignment_column": alignment_column,
            "alignment_orientation": "antiparallel",
            "strand_a_chain": chain_a_id,
            "strand_a_sequence_id": strand_a.sequence_id,
            "strand_a_sequence": strand_a.sequence,
            "strand_a_position": position_a + 1,
            "strand_a_base": strand_a.sequence[position_a].upper(),
            "strand_b_chain": chain_id_map_b[chain_b_id],
            "strand_b_sequence_id": strand_b.sequence_id,
            "strand_b_sequence": strand_b.sequence,
            "strand_b_position": position_b + 1,
            "strand_b_base": strand_b.sequence[position_b].upper(),
            "is_complementary": "yes",
        })
    return structure, rows