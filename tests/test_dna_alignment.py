import zlib
from io import StringIO

import numpy as np
import pytest
from Bio.PDB import PDBParser

from oxdna.models.biomolecular_sequences import NucleicAcidStrand
from oxdna.models.dna_alignment import DNAAlignmentResult
from oxdna.models.biopython_records import StructureRecord
from oxdna.util.biopython_structure import load_structure, save_structure
from oxdna.util.dna_alignment import (
    align_dna_strands,
    alignment_rows,
    build_dna_structure,
    make_pair_table,
    make_structure_file,
)


def strand(identifier, sequence, molecule_type="DNA"):
    return NucleicAcidStrand(sequence_id=identifier, sequence=sequence, molecule_type=molecule_type)


def distance(atom_a, atom_b):
    return float(np.linalg.norm(atom_a.coord - atom_b.coord))


def heavy_base_atoms(residue):
    phosphate_atoms = {"P", "O1P", "O2P", "OP1", "OP2"}
    return [atom for atom in residue if "'" not in atom.name and atom.name not in phosphate_atoms
            and atom.element != "H"]


class MemoryEngine:
    def __init__(self):
        self.records = []

    async def save(self, record):
        self.records.append(record)

    async def find(self, model, query):
        return [r for r in self.records if type(r) is model and
                all(r.model_dump_doc().get(k) == v["$eq"] for k, v in query.items())][::-1]

    async def find_one(self, model, query):
        return next(iter(await self.find(model, query)), None)


def test_antiparallel_alignment_reports_canonical_pairs_and_table():
    aligned = align_dna_strands([strand("a", "ACGT"), strand("b", "ACGT")])
    rows = alignment_rows(aligned)

    assert len(rows) == 4
    assert all(row["is_complementary"] == "yes" for row in rows)
    assert [row["strand_b_position"] for row in rows] == [4, 3, 2, 1]
    assert [(row["strand_a_base"], row["strand_b_base"]) for row in rows] == [
        ("A", "T"), ("C", "G"), ("G", "C"), ("T", "A"),
    ]

    table = make_pair_table(rows)
    assert table.name == "DNA base-pair alignment"
    assert table.heading == [
        "pair_index", "alignment_column", "alignment_orientation", "strand_a_chain",
        "strand_a_sequence_id", "strand_a_sequence", "strand_a_position", "strand_a_base",
        "strand_b_chain", "strand_b_sequence_id", "strand_b_sequence", "strand_b_position",
        "strand_b_base", "is_complementary",
    ]
    assert len(table.row) == 4
    assert table.row[0] == rows[0]
    record = StructureRecord(structure_id="dna", model_count=1)
    result = DNAAlignmentResult(pair_table=table, structure=record)
    assert result.pair_table is table
    assert result.structure is record
    assert "structure_file" not in DNAAlignmentResult.model_fields


def test_tata_atat_alignment_shows_chain_names_and_original_sequences():
    aligned = align_dna_strands([strand("first", "TATA"), strand("second", "ATAT")])
    rows = alignment_rows(aligned)
    table = make_pair_table(rows)
    row_count = len(rows)

    assert [row["strand_a_chain"] for row in rows] == ["A"] * row_count
    assert [row["strand_b_chain"] for row in rows] == ["B"] * row_count
    assert [row["strand_a_sequence_id"] for row in rows] == ["first"] * row_count
    assert [row["strand_b_sequence_id"] for row in rows] == ["second"] * row_count
    assert [row["strand_a_sequence"] for row in rows] == ["TATA"] * row_count
    assert [row["strand_b_sequence"] for row in rows] == ["ATAT"] * row_count
    assert [row["strand_b_position"] for row in rows if row["strand_b_position"] is not None] == [4, 3, 2, 1]
    assert [row["strand_b_base"] for row in rows if row["strand_b_base"] is not None] == list("TATA")
    assert [row["alignment_orientation"] for row in rows] == ["antiparallel"] * row_count
    assert table.heading == list(rows[0])
    assert "strand_a_id" not in table.heading
    assert "strand_b_id" not in table.heading


@pytest.mark.asyncio
async def test_alignment_structure_has_downloadable_pdb_file():
    aligned = align_dna_strands([strand("first", "TATA"), strand("second", "ATAT")])
    engine = MemoryEngine()
    record = await save_structure(engine, build_dna_structure(aligned))
    persisted_structure = await load_structure(engine, record)
    structure_file = make_structure_file(persisted_structure)

    assert structure_file.name == "dna_alignment.pdb"
    assert structure_file.in_memory
    assert structure_file.content
    assert structure_file.size > 0
    pdb_text = zlib.decompress(structure_file.content).decode("utf-8")
    lines = pdb_text.splitlines()
    assert {line[21] for line in lines if line.startswith("ATOM")} == {"A", "B"}
    model = PDBParser(QUIET=True).get_structure("download", StringIO(pdb_text))[0]
    residue_bases = {"DA": "A", "DC": "C", "DG": "G", "DT": "T"}
    assert {
        chain.id: "".join(residue_bases[residue.resname] for residue in chain)
        for chain in model
    } == {"A": "TATA", "B": "ATAT"}


def test_generated_dna_has_all_atoms_and_realistic_backbone_bonds():
    aligned = align_dna_strands([strand("a", "ACGT"), strand("b", "ACGT")])
    structure = build_dna_structure(aligned)

    for chain in structure[0]:
        residues = list(chain)
        assert "HO5'" in residues[0]
        assert "P" not in residues[0]
        assert "HO3'" in residues[-1]
        assert 0.7 <= distance(residues[0]["O5'"], residues[0]["HO5'"]) <= 1.2
        assert 0.7 <= distance(residues[-1]["O3'"], residues[-1]["HO3'"]) <= 1.2
        assert all(len(residue) >= 25 for residue in residues)
        assert [residue.resname for residue in residues] == ["DA", "DC", "DG", "DT"]
        for residue in residues:
            assert 1.3 <= distance(residue["O5'"], residue["C5'"]) <= 1.7
            assert 1.3 <= distance(residue["C1'"], residue["C2'"]) <= 1.7
            glycosidic_nitrogen = "N9" if residue.resname in ("DA", "DG") else "N1"
            assert 1.4 <= distance(residue["C1'"], residue[glycosidic_nitrogen]) <= 1.7
            if "P" in residue:
                assert 1.3 <= distance(residue["P"], residue["O1P"]) <= 1.7
                assert 1.3 <= distance(residue["P"], residue["O2P"]) <= 1.7
                assert 1.3 <= distance(residue["P"], residue["O5'"]) <= 1.7
        for residue, next_residue in zip(residues, residues[1:]):
            assert 1.4 <= distance(residue["O3'"], next_residue["P"]) <= 1.9


def test_canonical_base_pairs_have_contacting_atomistic_bases():
    aligned = align_dna_strands([strand("a", "ACGT"), strand("b", "ACGT")])
    structure = build_dna_structure(aligned)
    chain_a, chain_b = structure[0]["A"], structure[0]["B"]

    for column in aligned[0].columns:
        residue_a = chain_a[(" ", column.strand_a_index + 1, " ")]
        residue_b = chain_b[(" ", column.strand_b_index + 1, " ")]
        minimum_distance = min(distance(atom_a, atom_b)
                               for atom_a in heavy_base_atoms(residue_a)
                               for atom_b in heavy_base_atoms(residue_b))
        assert 2.4 <= minimum_distance <= 3.8


def test_mismatched_base_pair_is_rotated_to_reduce_heavy_atom_overlap():
    aligned = align_dna_strands([strand("a", "A"), strand("b", "A")])
    structure = build_dna_structure(aligned)
    residue_a, residue_b = structure[0]["A"][1], structure[0]["B"][1]

    minimum_distance = min(distance(atom_a, atom_b)
                           for atom_a in heavy_base_atoms(residue_a)
                           for atom_b in heavy_base_atoms(residue_b))
    assert minimum_distance >= 2.4


def test_single_and_long_strands_keep_terminal_and_backbone_geometry():
    single = build_dna_structure(align_dna_strands([strand("a", "A"), strand("b", "T")]))
    for chain in single[0]:
        residue = chain[1]
        assert "HO5'" in residue
        assert "HO3'" in residue
        assert "P" not in residue

    sequence = "ACGTACGTACGTAC"
    extended = build_dna_structure(align_dna_strands([strand("a", sequence), strand("b", sequence)]))
    for chain in extended[0]:
        assert len(chain) == len(sequence)
        for residue, next_residue in zip(chain.child_list, chain.child_list[1:]):
            assert 1.4 <= distance(residue["O3'"], next_residue["P"]) <= 1.9


def test_ambiguous_bases_are_rejected_for_all_atom_construction():
    aligned = align_dna_strands([strand("a", "AN"), strand("b", "NT")])
    with pytest.raises(ValueError, match="unambiguous A, C, G, and T"):
        build_dna_structure(aligned)


def test_internal_gap_is_reported_and_structure_retains_unpaired_bases():
    aligned = align_dna_strands([
        strand("long", "AAAACCCCGGGG"),
        strand("short", "CCCCTTTT"),
    ])
    columns = aligned[0].columns
    rows = alignment_rows(aligned)
    structure = build_dna_structure(aligned)

    assert any(column.strand_a_index is not None and column.strand_b_index is None for column in columns)
    assert sum(row["is_complementary"] == "yes" for row in rows) == 8
    model = structure[0]
    assert [len(chain) for chain in model] == [12, 8]
    assert all(len(residue) >= 25 for chain in model for residue in chain)
    for chain in model:
        for residue, next_residue in zip(chain.child_list, chain.child_list[1:]):
            assert 1.4 <= distance(residue["O3'"], next_residue["P"]) <= 1.9


@pytest.mark.asyncio
async def test_generated_structure_persists_as_structure_record():
    aligned = align_dna_strands([strand("a", "ACGT"), strand("b", "ACGT")])
    engine = MemoryEngine()
    record = await save_structure(engine, build_dna_structure(aligned))
    assert isinstance(record, StructureRecord)
    assert record.structure_id == "dna_alignment"
    assert any(type(saved).__name__ == "ModelRecord" for saved in engine.records)


def test_three_strand_system_builds_three_helical_arms():
    aligned = align_dna_strands([
        strand("a", "ACGT"),
        strand("b", "ACGT"),
        strand("c", "ACGT"),
    ])
    structure = build_dna_structure(aligned)

    assert len(aligned) == 3
    assert [chain.id for chain in structure[0]] == list("ABCDEF")
    assert [len(chain) for chain in structure[0]] == [4] * 6
    rows = alignment_rows(aligned)
    assert [(rows[index * 4]["strand_a_chain"], rows[index * 4]["strand_b_chain"])
            for index in range(3)] == [("A", "B"), ("C", "D"), ("E", "F")]
    pair_atoms = [
        [atom.coord for chain_id in pair for residue in structure[0][chain_id] for atom in residue]
        for pair in (("A", "B"), ("C", "D"), ("E", "F"))
    ]
    for pair_index in range(len(pair_atoms)):
        for other_index in range(pair_index + 1, len(pair_atoms)):
            separation = np.linalg.norm(
                np.asarray(pair_atoms[pair_index])[:, None, :] - np.asarray(pair_atoms[other_index])[None, :, :],
                axis=2,
            ).min()
            assert separation > 3.0


@pytest.mark.parametrize("sequence", ["", "ACU", "AC?T"])
def test_invalid_or_empty_dna_sequence_is_rejected(sequence):
    with pytest.raises(ValueError, match="empty|invalid bases"):
        align_dna_strands([strand("a", sequence), strand("b", "ACGT")])


def test_rna_and_single_strand_systems_are_rejected():
    with pytest.raises(ValueError, match="not DNA"):
        align_dna_strands([strand("rna", "ACGU", "RNA"), strand("dna", "ACGT")])
    with pytest.raises(ValueError, match="at least two"):
        align_dna_strands([strand("only", "ACGT")])