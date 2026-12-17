from importlib import import_module
from math import isclose
import zlib

import numpy as np
import pytest
from simstack.core.node_runner import NodeRunner

from oxdna.models.biomolecular_sequences import NucleicAcidStrand
from oxdna.nodes.prepare_fusion import _prepare_fusion_outputs
from oxdna.util.dna_alignment import align_dna_strands, build_dna_structure, make_structure_file
from oxdna.util.dna_geometry import phosphate_coordinate
from oxdna.util.prepare_fusion import (
    _check_inter_system_clashes,
    _check_inter_system_atom_clashes,
    _translate_chain,
    build_fusion_candidate,
    prepare_fusion_structure,
    validate_fusion_structure,
)


def strand(identifier, sequence, molecule_type="DNA"):
    return NucleicAcidStrand(sequence_id=identifier, sequence=sequence, molecule_type=molecule_type)


def sticky_end_systems():
    return (
        [strand("a_long", "AAAACCCC"), strand("a_short", "GGGG")],
        [strand("b_long", "TTTTGGGG"), strand("b_short", "CCCC")],
    )


def clashing_multi_arm_systems():
    return (
        [strand("a_long", "AAAACCCC"), strand("a_short", "GGGG"), strand("a_shorter", "AA")],
        [strand("b_long", "TTTTGGGG"), strand("b_short", "CCCC"), strand("b_shorter", "TT")],
    )


def test_fusion_rejects_intersecting_multi_arm_systems():
    strands_a, strands_b = clashing_multi_arm_systems()
    structure, _ = prepare_fusion_structure(strands_a, strands_b)
    structure[0]["J"][1]["C1'"].set_coord(structure[0]["D"][1]["C1'"].get_coord().copy())

    with pytest.raises(ValueError, match=r"clash.*chain D.*chain J"):
        _check_inter_system_clashes(structure, list("ABCDEF"), list("GHIJKL"))


def test_sticky_ends_form_an_antiparallel_ideal_helix():
    strands_a, strands_b = sticky_end_systems()

    structure, rows = prepare_fusion_structure(strands_a, strands_b)

    assert len(rows) == 4
    assert [row["strand_a_position"] for row in rows] == [1, 2, 3, 4]
    assert [row["strand_b_position"] for row in rows] == [4, 3, 2, 1]
    assert [(row["strand_a_base"], row["strand_b_base"]) for row in rows] == [
        ("A", "T"), ("A", "T"), ("A", "T"), ("A", "T"),
    ]
    assert all(row["is_complementary"] == "yes" for row in rows)
    assert len(structure[0]) == 4

    chain_a = structure[0][rows[0]["strand_a_chain"]]
    chain_b = structure[0][rows[0]["strand_b_chain"]]
    base_pair_centers = []
    for row in rows:
        residue_a = chain_a[row["strand_a_position"]]
        residue_b = chain_b[row["strand_b_position"]]
        nitrogen_a = "N9" if row["strand_a_base"] in "AG" else "N1"
        nitrogen_b = "N9" if row["strand_b_base"] in "AG" else "N1"
        nitrogen_distance = np.linalg.norm(
            residue_a[nitrogen_a].get_coord() - residue_b[nitrogen_b].get_coord(),
        )
        assert 8.5 <= nitrogen_distance <= 9.5
        phosphate_a = phosphate_coordinate(residue_a)
        phosphate_b = phosphate_coordinate(residue_b)
        assert 18.0 <= np.linalg.norm(phosphate_a - phosphate_b) <= 21.0
        base_pair_centers.append((phosphate_a + phosphate_b) / 2)

    assert all(3.0 <= np.linalg.norm(right - left) <= 3.8
               for left, right in zip(base_pair_centers, base_pair_centers[1:]))
    pdb_file = make_structure_file(structure, "prepare_fusion.pdb")
    assert pdb_file.name == "prepare_fusion.pdb"
    assert pdb_file.in_memory
    assert zlib.decompress(pdb_file.content).decode("utf-8").count("ATOM") > 0


def test_fusion_preserves_internal_geometry_and_does_not_mutate_input_sequences():
    strands_a, strands_b = sticky_end_systems()
    input_snapshots = [[item.model_dump() for item in system] for system in (strands_a, strands_b)]
    original = build_dna_structure(align_dna_strands(strands_a))[0]["A"]
    original_distance = np.linalg.norm(phosphate_coordinate(original[1]) - phosphate_coordinate(original[2]))
    structure_a, _ = prepare_fusion_structure(strands_a, strands_b)

    chain = structure_a[0]["A"]
    fused_distance = np.linalg.norm(phosphate_coordinate(chain[1]) - phosphate_coordinate(chain[2]))
    assert isclose(fused_distance, original_distance, abs_tol=1e-8)
    assert [[item.model_dump() for item in system] for system in (strands_a, strands_b)] == input_snapshots


def test_no_available_canonical_complement_fails_explicitly():
    fully_paired_a = [strand("a1", "ACGT"), strand("a2", "ACGT")]
    fully_paired_b = [strand("b1", "ACGT"), strand("b2", "ACGT")]

    with pytest.raises(ValueError, match="no available complementary bases"):
        prepare_fusion_structure(fully_paired_a, fully_paired_b)


def test_single_complementary_base_fusion_preserves_glycosidic_bonds():
    structure, rows = prepare_fusion_structure(
        [strand("a", "ACCCC"), strand("a_other", "GGGG")],
        [strand("b", "TGGGG"), strand("b_other", "CCCC")],
    )
    assert len(rows) == 1
    for row in rows:
        for side in ("a", "b"):
            chain = structure[0][row[f"strand_{side}_chain"]]
            residue = chain[row[f"strand_{side}_position"]]
            nitrogen = "N9" if residue.resname in ("DA", "DG") else "N1"
            bond_length = np.linalg.norm(residue["C1'"].get_coord() - residue[nitrogen].get_coord())
            assert 1.4 <= bond_length <= 1.7


def test_ambiguous_bases_are_not_used_as_cross_system_complements():
    strands_a = [strand("a_long", "NNNNCCCC"), strand("a_short", "GGGG")]
    strands_b = [strand("b_long", "NNNNGGGG"), strand("b_short", "CCCC")]

    with pytest.raises(ValueError, match="no available complementary bases"):
        prepare_fusion_structure(strands_a, strands_b)


def test_fusion_displaces_a_clashing_non_connector_chain():
    strands_a, strands_b = sticky_end_systems()
    aligned_a = align_dna_strands(strands_a)
    aligned_b = align_dna_strands(strands_b)
    structure, rows = build_fusion_candidate(strands_a, strands_b, aligned_a, aligned_b)
    validate_fusion_structure(structure, len(aligned_a), rows)
    original_rows = [row.copy() for row in rows]

    connector_chain_ids = {rows[0]["strand_a_chain"], rows[0]["strand_b_chain"]}
    moving_chain_id = next(chain_id for chain_id in ("A", "B") if chain_id not in connector_chain_ids)
    moving_chain = structure[0][moving_chain_id]
    other_atoms = [
        atom
        for chain_id in ("C", "D")
        for atom in structure[0][chain_id].get_atoms()
        if atom.id in {"P", "C1'", "N1", "N9"}
    ]
    moving_anchors = [
        atom for atom in moving_chain.get_atoms() if atom.id in {"P", "C1'", "N1", "N9"}
    ]
    distance, moving_atom, other_atom = min(
        (
            np.linalg.norm(moving_atom.coord - other_atom.coord), moving_atom, other_atom
        )
        for moving_atom in moving_anchors
        for other_atom in other_atoms
    )
    displacement = max(0.5, np.ceil((distance - 2.0) / 0.5) * 0.5)
    assert displacement <= 5.0
    toward_other = other_atom.coord - moving_atom.coord
    offset = toward_other / np.linalg.norm(toward_other) * displacement
    _translate_chain(moving_chain, offset)
    before_coordinates = {
        chain_id: np.asarray([atom.coord.copy() for atom in structure[0][chain_id].get_atoms()])
        for chain_id in structure[0].child_dict
    }
    with pytest.raises(ValueError, match="inter-system anchor clash"):
        _check_inter_system_clashes(structure, ["A", "B"], ["C", "D"])

    validate_fusion_structure(structure, len(aligned_a), rows)

    _check_inter_system_clashes(structure, ["A", "B"], ["C", "D"])
    _check_inter_system_atom_clashes(structure, ["A", "B"], ["C", "D"])
    assert rows == original_rows
    for row in rows:
        chain_a = structure[0][row["strand_a_chain"]]
        chain_b = structure[0][row["strand_b_chain"]]
        residue_a = chain_a[row["strand_a_position"]]
        residue_b = chain_b[row["strand_b_position"]]
        nitrogen_a = "N9" if residue_a.resname in ("DA", "DG") else "N1"
        nitrogen_b = "N9" if residue_b.resname in ("DA", "DG") else "N1"
        distance = np.linalg.norm(residue_a[nitrogen_a].coord - residue_b[nitrogen_b].coord)
        assert 8.5 <= distance <= 9.5
    moved_chains = []
    for chain_id in structure[0].child_dict:
        after_coordinates = np.asarray([atom.coord for atom in structure[0][chain_id].get_atoms()])
        delta = after_coordinates - before_coordinates[chain_id]
        assert np.allclose(delta, delta[0], atol=1e-8)
        if np.linalg.norm(delta[0]) > 1e-6:
            assert np.linalg.norm(delta[0]) <= 5.0 + 1e-8
            moved_chains.append(chain_id)
    assert moved_chains == [moving_chain_id]


def test_valid_fusion_keeps_alignments_and_pdb_output():
    runner = NodeRunner("prepare_fusion", "test")
    strands_a, strands_b = sticky_end_systems()
    structure, connecting_pairs = _prepare_fusion_outputs(strands_a, strands_b, runner)

    assert len(structure[0]) == 4
    assert len(connecting_pairs.row) == 4
    assert runner.alignment_a.row and runner.alignment_b.row
    assert runner.connecting_pairs.row == connecting_pairs.row
    _check_inter_system_clashes(structure, list("AB"), list("CD"))
    _check_inter_system_atom_clashes(structure, list("AB"), list("CD"))
    (pdb_file,) = runner.files
    assert pdb_file.name == "prepare_fusion.pdb"
    assert zlib.decompress(pdb_file.content).startswith(b"ATOM")


def test_shared_duplex_fusion_translates_system_b_as_a_rigid_unit():
    shared = strand("shared", "ACGTACGT")
    strands_a = [shared, strand("a_long", "AAAACCCC")]
    strands_b = [strand("b_long", "TTTTGGGG"), shared]
    aligned_a = align_dna_strands(strands_a)
    aligned_b = align_dna_strands(strands_b)
    original_structure, original_rows = build_fusion_candidate(
        strands_a, strands_b, aligned_a, aligned_b,
    )
    original_coordinates = {
        chain_id: np.asarray([atom.coord.copy() for atom in original_structure[0][chain_id].get_atoms()])
        for chain_id in original_structure[0].child_dict
    }
    runner = NodeRunner("prepare_fusion", "test")

    structure, connecting_pairs = _prepare_fusion_outputs(strands_a, strands_b, runner)

    assert runner.alignment_a.row and runner.alignment_b.row
    assert runner.connecting_pairs.row == original_rows == connecting_pairs.row
    _check_inter_system_clashes(structure, list("AB"), list("CD"))
    _check_inter_system_atom_clashes(structure, list("AB"), list("CD"))
    for row in connecting_pairs.row:
        residue_a = structure[0][row["strand_a_chain"]][row["strand_a_position"]]
        residue_b = structure[0][row["strand_b_chain"]][row["strand_b_position"]]
        nitrogen_a = "N9" if residue_a.resname in ("DA", "DG") else "N1"
        nitrogen_b = "N9" if residue_b.resname in ("DA", "DG") else "N1"
        distance = np.linalg.norm(residue_a[nitrogen_a].coord - residue_b[nitrogen_b].coord)
        assert 8.5 <= distance <= 11.0

    translations = []
    for chain_id in "AB":
        coordinates = np.asarray([atom.coord for atom in structure[0][chain_id].get_atoms()])
        assert np.allclose(coordinates, original_coordinates[chain_id], atol=1e-8)
    for chain_id in "CD":
        coordinates = np.asarray([atom.coord for atom in structure[0][chain_id].get_atoms()])
        delta = coordinates - original_coordinates[chain_id]
        assert np.allclose(delta, delta[0], atol=1e-8)
        translations.append(delta[0])
    assert np.allclose(translations[0], translations[1], atol=1e-8)
    assert 5.0 < np.linalg.norm(translations[0]) <= 20.0
    assert [file.name for file in runner.files] == ["prepare_fusion.pdb"]


def test_failed_fusion_keeps_candidate_pdb(monkeypatch):
    runner = NodeRunner("prepare_fusion", "test")
    strands_a, strands_b = sticky_end_systems()

    def reject_candidate(*args):
        raise ValueError("unrealistic candidate")

    monkeypatch.setattr(
        import_module("oxdna.nodes.prepare_fusion"), "validate_fusion_structure", reject_candidate,
    )
    with pytest.raises(ValueError, match="unrealistic candidate"):
        _prepare_fusion_outputs(strands_a, strands_b, runner)

    assert runner.alignment_a.row and runner.alignment_b.row
    assert runner.connecting_pairs.row
    assert not hasattr(runner, "result")
    (candidate,) = runner.files
    assert candidate.name == "prepare_fusion_candidate.pdb"
    assert zlib.decompress(candidate.content).startswith(b"ATOM")


def test_no_connection_keeps_input_alignments_without_a_candidate():
    runner = NodeRunner("prepare_fusion", "test")
    fully_paired = [strand("duplex_a", "ACGT"), strand("duplex_b", "ACGT")]
    with pytest.raises(ValueError, match="no available complementary bases"):
        _prepare_fusion_outputs(fully_paired, fully_paired, runner)

    assert runner.alignment_a.row and runner.alignment_b.row
    assert not hasattr(runner, "connecting_pairs")
    assert not runner.files


def test_unrepresentable_structure_keeps_all_alignment_pairs():
    runner = NodeRunner("prepare_fusion", "test")
    many_strands = [strand(f"arm_{index}", "AAAA") for index in range(9)]
    _, strands_b = sticky_end_systems()
    with pytest.raises(ValueError, match="at most 31 DNA pair alignments"):
        _prepare_fusion_outputs(many_strands, strands_b, runner)

    assert len({row["pair_index"] for row in runner.alignment_a.row}) == 36
    assert runner.alignment_b.row
    assert not runner.files


@pytest.mark.parametrize(
    ("strands_a", "strands_b", "message"),
    [
        ([strand("empty", ""), strand("other", "ACGT")], sticky_end_systems()[1], "must not be empty"),
        ([strand("invalid", "ACU"), strand("other", "ACGT")], sticky_end_systems()[1], "invalid bases"),
        ([strand("rna", "ACGU", "RNA"), strand("other", "ACGT")], sticky_end_systems()[1], "not DNA"),
        ([strand("single", "ACGT")], sticky_end_systems()[1], "at least two DNA strands"),
    ],
)
def test_invalid_dna_systems_are_rejected(strands_a, strands_b, message):
    with pytest.raises(ValueError, match=message):
        prepare_fusion_structure(strands_a, strands_b)