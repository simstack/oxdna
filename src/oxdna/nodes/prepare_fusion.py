from simstack.core.context import context
from simstack.core.node import node
from simstack.core.simstack_result import SimstackResult

from oxdna.models.biomolecular_sequences import BioMolecularSequenceSystem
from oxdna.models.dna_alignment import DNAAlignmentResult
from oxdna.util.biopython_structure import save_structure
from oxdna.util.dna_alignment import align_dna_strands, alignment_rows, make_pair_table, make_structure_file
from oxdna.util.prepare_fusion import build_fusion_candidate, validate_fusion_structure


def _prepare_fusion_outputs(strands_a, strands_b, node_runner):
    aligned_a = align_dna_strands(strands_a)
    node_runner.alignment_a = make_pair_table(alignment_rows(aligned_a))
    node_runner.alignment_a.name = "DNA alignment for system A"
    aligned_b = align_dna_strands(strands_b)
    node_runner.alignment_b = make_pair_table(alignment_rows(aligned_b))
    node_runner.alignment_b.name = "DNA alignment for system B"

    structure, connecting_rows = build_fusion_candidate(strands_a, strands_b, aligned_a, aligned_b)
    pair_table = make_pair_table(connecting_rows)
    pair_table.name = "DNA fusion connecting base pairs"
    node_runner.connecting_pairs = pair_table
    try:
        validate_fusion_structure(structure, len(aligned_a), connecting_rows)
    except ValueError:
        node_runner.files.append(make_structure_file(structure, "prepare_fusion_candidate.pdb"))
        raise
    node_runner.files.append(make_structure_file(structure, "prepare_fusion.pdb"))
    partner_a_count = 2 * len(aligned_a)
    partner_b_count = 2 * len(aligned_b)
    partner_a_strands = list(range(1, partner_a_count + 1))
    partner_b_strands = list(range(partner_a_count + 1, partner_a_count + partner_b_count + 1))
    return structure, pair_table, partner_a_strands, partner_b_strands


@node
async def prepare_fusion(
    system_a: BioMolecularSequenceSystem,
    system_b: BioMolecularSequenceSystem,
    **kwargs,
) -> SimstackResult:
    """Align two DNA systems and place their longest complementary overhangs together.

    SimstackResult:
        result (DNAAlignmentResult): Connecting base-pair table and validated fused structure.
        alignment_a (SimpleTable): Alignment of input system A, when available.
        alignment_b (SimpleTable): Alignment of input system B, when available.
        connecting_pairs (SimpleTable): Cross-system base pairs, when available.
        files (List[FileStack]): Downloadable fused PDB, including rejected candidates for inspection.
    """
    node_runner = kwargs["node_runner"]
    try:
        if system_a.protein_ids or system_b.protein_ids:
            raise ValueError("the sequence systems must contain DNA only; protein references are not allowed")
        strands_a, proteins_a = await system_a.resolve_async(context.db)
        strands_b, proteins_b = await system_b.resolve_async(context.db)
        if proteins_a or proteins_b:
            raise ValueError("the sequence systems must contain DNA only; proteins were resolved")

        structure, pair_table, partner_a_strands, partner_b_strands = _prepare_fusion_outputs(
            strands_a, strands_b, node_runner
        )
        structure_record = await save_structure(context.db, structure)
        await context.db.save(pair_table)
        node_runner.result = DNAAlignmentResult(
            pair_table=pair_table,
            structure=structure_record,
            partner_a_strands=partner_a_strands,
            partner_b_strands=partner_b_strands,
        )
        return node_runner.succeed()
    except Exception as exc:
        node_runner.error(str(exc))
        return node_runner.fail(str(exc))