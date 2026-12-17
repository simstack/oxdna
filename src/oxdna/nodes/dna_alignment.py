from simstack.core.context import context
from simstack.core.node import node

from oxdna.models.biomolecular_sequences import BioMolecularSequenceSystem
from oxdna.models.dna_alignment import DNAAlignmentResult
from oxdna.util.biopython_structure import load_structure, save_structure
from oxdna.util.dna_alignment import (
    align_dna_strands,
    alignment_rows,
    build_dna_structure,
    make_pair_table,
    make_structure_file,
)


@node
async def dna_alignment(system: BioMolecularSequenceSystem, **kwargs) -> DNAAlignmentResult:
    """Align DNA strands, report base-pair columns, and persist all-atom ideal helices.

    SimstackResult:
        result (DNAAlignmentResult): Alignment table and persisted structure.
        files (List[FileStack]): Downloadable all-atom PDB for the persisted structure.
    """
    node_runner = kwargs.get("node_runner")
    try:
        if system.protein_ids:
            raise ValueError("the sequence system must contain DNA only; protein references are not allowed")
        strands, proteins = await system.resolve_async(context.db)
        if proteins:
            raise ValueError("the sequence system must contain DNA only; proteins were resolved")
        aligned_pairs = align_dna_strands(strands)
        structure = build_dna_structure(aligned_pairs)
        structure_record = await save_structure(context.db, structure)
        persisted_structure = await load_structure(context.db, structure_record)
        table = make_pair_table(alignment_rows(aligned_pairs))
        await context.db.save(table)
        result = DNAAlignmentResult(pair_table=table, structure=structure_record)
        if node_runner is None:
            return result
        node_runner.result = result
        node_runner.files.append(make_structure_file(persisted_structure))
        return node_runner.succeed()
    except Exception as exc:
        if node_runner is None:
            raise
        node_runner.error(str(exc))
        return node_runner.fail(str(exc))