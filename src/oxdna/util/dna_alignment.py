"""DNA sequence alignment and idealized B-DNA structure construction."""

from collections import Counter
from dataclasses import dataclass
from io import StringIO
from itertools import combinations
from math import cos, pi, sin

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBIO
from Bio.PDB.Model import Model
from Bio.PDB.Structure import Structure
from Bio.Seq import Seq
from simstack.models import FileStack
from simstack.models.simple_table import SimpleTable

from oxdna.models.biomolecular_sequences import NucleicAcidStrand
from oxdna.util.dna_geometry import build_atomistic_strand, relieve_mismatch_base_clashes


_DNA_ALPHABET = frozenset("ACGTRYSWKMBDHVN")
_COMPLEMENTS = {"A": "T", "T": "A", "C": "G", "G": "C"}
_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def _chain_id(pair_index, strand_side, *, required=True):
    chain_index = pair_index * 2 + strand_side
    if chain_index < 0 or chain_index >= len(_CHAIN_IDS):
        if not required:
            return None
        raise ValueError(f"at most {len(_CHAIN_IDS) // 2} DNA pair alignments can be represented")
    return _CHAIN_IDS[chain_index]


@dataclass(frozen=True)
class AlignmentColumn:
    strand_a_index: int | None
    strand_b_index: int | None
    strand_a_base: str | None
    strand_b_base: str | None
    is_complementary: bool


@dataclass(frozen=True)
class AlignedStrandPair:
    pair_index: int
    strand_a: NucleicAcidStrand
    strand_b: NucleicAcidStrand
    columns: tuple[AlignmentColumn, ...]


def _validate_dna_strands(strands):
    if len(strands) < 2:
        raise ValueError("at least two DNA strands are required")
    for strand in strands:
        if strand.molecule_type != "DNA":
            raise ValueError(f"strand {strand.id} is {strand.molecule_type}, not DNA")
        sequence = strand.sequence.upper()
        if not sequence:
            raise ValueError(f"DNA strand {strand.id} must not be empty")
        invalid = sorted(set(sequence) - _DNA_ALPHABET)
        if invalid:
            raise ValueError(f"DNA strand {strand.id} contains invalid bases: {''.join(invalid)}")


def _alignment_columns(alignment, strand_a, strand_b):
    columns = []
    coordinates = alignment.coordinates
    for index in range(coordinates.shape[1] - 1):
        a_start, b_start = coordinates[:, index]
        a_end, b_end = coordinates[:, index + 1]
        a_length = int(a_end - a_start)
        b_length = int(b_end - b_start)
        if a_length and b_length:
            if a_length != b_length:
                raise ValueError("alignment contains an unsupported unequal diagonal block")
            for offset in range(a_length):
                a_index = int(a_start) + offset
                b_index = len(strand_b.sequence) - 1 - int(b_start + offset)
                base_a = strand_a.sequence[a_index].upper()
                base_b = strand_b.sequence[b_index].upper()
                columns.append(AlignmentColumn(a_index, b_index, base_a, base_b,
                                               _COMPLEMENTS.get(base_a) == base_b))
        elif a_length:
            for a_index in range(int(a_start), int(a_end)):
                base_a = strand_a.sequence[a_index].upper()
                columns.append(AlignmentColumn(a_index, None, base_a, None, False))
        elif b_length:
            for b_reverse_index in range(int(b_start), int(b_end)):
                b_index = len(strand_b.sequence) - 1 - b_reverse_index
                base_b = strand_b.sequence[b_index].upper()
                columns.append(AlignmentColumn(None, b_index, None, base_b, False))
    return tuple(columns)


def align_dna_strands(strands):
    """Globally align every strand pair in antiparallel orientation."""
    strands = list(strands)
    _validate_dna_strands(strands)
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -2.0
    aligner.open_gap_score = -2.0
    aligner.extend_gap_score = -0.5

    aligned_pairs = []
    for pair_index, (strand_a, strand_b) in enumerate(combinations(strands, 2)):
        sequence_a = strand_a.sequence.upper()
        sequence_b_reverse = str(Seq(strand_b.sequence.upper()).reverse_complement())
        alignment = aligner.align(sequence_a, sequence_b_reverse)[0]
        aligned_pairs.append(AlignedStrandPair(
            pair_index=pair_index,
            strand_a=strand_a,
            strand_b=strand_b,
            columns=_alignment_columns(alignment, strand_a, strand_b),
        ))
    return aligned_pairs


def alignment_rows(aligned_pairs):
    """Convert alignment columns to rows with chain IDs and original sequences."""
    rows = []
    for pair in aligned_pairs:
        for column_index, column in enumerate(pair.columns, start=1):
            rows.append({
                "pair_index": pair.pair_index,
                "alignment_column": column_index,
                "alignment_orientation": "antiparallel",
                "strand_a_chain": _chain_id(pair.pair_index, 0, required=False),
                "strand_a_sequence_id": pair.strand_a.sequence_id,
                "strand_a_sequence": pair.strand_a.sequence,
                "strand_a_position": None if column.strand_a_index is None else column.strand_a_index + 1,
                "strand_a_base": column.strand_a_base,
                "strand_b_chain": _chain_id(pair.pair_index, 1, required=False),
                "strand_b_sequence_id": pair.strand_b.sequence_id,
                "strand_b_sequence": pair.strand_b.sequence,
                "strand_b_position": None if column.strand_b_index is None else column.strand_b_index + 1,
                "strand_b_base": column.strand_b_base,
                "is_complementary": "yes" if column.is_complementary else "no",
            })
    return rows


def make_pair_table(rows):
    """Create a SimStack SimpleTable for aligned columns."""
    table = SimpleTable(name="DNA base-pair alignment")
    for column, column_type in (
        ("pair_index", "number"),
        ("alignment_column", "number"),
        ("alignment_orientation", "string"),
        ("strand_a_chain", "string"),
        ("strand_a_sequence_id", "string"),
        ("strand_a_sequence", "string"),
        ("strand_a_position", "number"),
        ("strand_a_base", "string"),
        ("strand_b_chain", "string"),
        ("strand_b_sequence_id", "string"),
        ("strand_b_sequence", "string"),
        ("strand_b_position", "number"),
        ("strand_b_base", "string"),
        ("is_complementary", "string"),
    ):
        table.add_column(column, column_type)
    for row in rows:
        table.add_row(row)
    return table


def make_structure_file(structure, filename="dna_alignment.pdb"):
    """Serialize an all-atom idealized DNA structure as a downloadable PDB FileStack."""
    writer = PDBIO()
    writer.set_structure(structure)
    output = StringIO()
    writer.save(output)
    return FileStack.from_string(output.getvalue(), filename)


def build_dna_structure(aligned_pairs):
    """Build all-atom ideal B-DNA arms as a Biopython structure.

    Atomic geometry is propagated from the bundled tacoxDNA all-atom template.
    Each strand remains continuous across alignment gaps; gaps affect the
    register but do not imply a modeled loop. Mismatched bases are rotated
    around their glycosidic bonds to reduce steric overlap. This is an ideal
    starting model, not a force-field-relaxed structure.
    """
    if not aligned_pairs:
        raise ValueError("at least one aligned DNA strand pair is required")
    if len(aligned_pairs) * 2 > len(_CHAIN_IDS):
        raise ValueError(f"at most {len(_CHAIN_IDS) // 2} DNA pair alignments can be represented")
    structure = Structure("dna_alignment")
    model = Model(0, serial_num=1)
    structure.add(model)
    arm_count = len(aligned_pairs)
    serial_number = 1
    arm_radius = 0.0 if arm_count == 1 else max(16.0, 12.0 / sin(pi / arm_count))

    for pair in aligned_pairs:
        angle = 2 * pi * pair.pair_index / arm_count
        if arm_count == 1:
            axis = np.array([0.0, 0.0, 1.0])
            radial_u = np.array([1.0, 0.0, 0.0])
            radial_v = np.array([0.0, 1.0, 0.0])
        else:
            axis = np.array([cos(angle), sin(angle), 0.0])
            radial_u = np.array([-sin(angle), cos(angle), 0.0])
            radial_v = np.array([0.0, 0.0, 1.0])

        reverse_length = len(pair.strand_b.sequence) - 1
        register_offsets = [column.strand_a_index - (reverse_length - column.strand_b_index)
                            for column in pair.columns
                            if column.strand_a_index is not None and column.strand_b_index is not None]
        register = (sorted(Counter(register_offsets).items(),
                           key=lambda item: (-item[1], abs(item[0]), item[0]))[0][0]
                    if register_offsets else 0)
        chain_a_id = _chain_id(pair.pair_index, 0)
        chain_b_id = _chain_id(pair.pair_index, 1)
        chain_a, serial_number = build_atomistic_strand(
            pair.strand_a.sequence, chain_a_id, range(len(pair.strand_a.sequence)), "A", serial_number,
        )
        positions_b = [reverse_length - index + register for index in range(len(pair.strand_b.sequence))]
        chain_b, serial_number = build_atomistic_strand(
            pair.strand_b.sequence, chain_b_id, positions_b, "B", serial_number,
        )
        for column in pair.columns:
            if (column.strand_a_index is not None and column.strand_b_index is not None and
                    not column.is_complementary):
                relieve_mismatch_base_clashes(
                    chain_a[(" ", column.strand_a_index + 1, " ")],
                    chain_b[(" ", column.strand_b_index + 1, " ")],
                )

        if arm_count > 1:
            origin = axis * arm_radius
            for chain in (chain_a, chain_b):
                for residue in chain:
                    for atom in residue:
                        local_x, local_y, local_z = atom.coord
                        atom.set_coord(origin + radial_u * local_x + radial_v * local_y + axis * local_z)
        model.add(chain_a)
        model.add(chain_b)
    return structure