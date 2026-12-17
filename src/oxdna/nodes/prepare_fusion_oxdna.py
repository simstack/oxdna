from simstack.core.context import context
from simstack.core.node import node
from simstack.models import FileStack

from oxdna.models.biomolecular_sequences import BioMolecularSequenceSystem
from oxdna.nodes.oxdna_fusion_score import _child_result
from taxcoxDNA.models.converters import TacoConversionResult, XYZToOxdnaInput
from taxcoxDNA.nodes.converters import xyz_to_oxdna


def duplex_inputs(strands_a, strands_b):
    if len(strands_a) != 1 or len(strands_b) != 1:
        raise ValueError("each system must contain exactly one DNA strand")
    a, b = strands_a[0], strands_b[0]
    if any(strand.molecule_type != "DNA" or strand.circular for strand in (a, b)):
        raise ValueError("both strands must be linear DNA")
    sequence = a.sequence.upper()
    other = b.sequence.upper()
    if len(sequence) < 2 or any(base not in "ACGT" for base in sequence + other):
        raise ValueError("strands must contain at least two canonical DNA bases")
    if other != sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]:
        raise ValueError("strands must be full-length reverse complements")
    centerline = "".join(f"0 0 {index * 0.3897628551303122:.12f}\n" for index in range(len(sequence)))
    return centerline, sequence


@node
async def prepare_fusion_oxdna(
    system_a: BioMolecularSequenceSystem,
    system_b: BioMolecularSequenceSystem,
    **kwargs,
) -> TacoConversionResult:
    """Generate an ideal linear duplex from two fully complementary single-strand systems.

    The straight centerline is an initial geometry, not an equilibrated structure.
    Systems with overhangs, mismatches, circular strands or multiple strands are unsupported.

    SimstackResult:
        result (TacoConversionResult): Generated oxDNA topology and configuration.
        files (List[FileStack]): Downloadable oxDNA files and generated centerline.
    """
    runner = kwargs.get("node_runner")
    try:
        if system_a.protein_ids or system_b.protein_ids:
            raise ValueError("the sequence systems must contain DNA only")
        strands_a, proteins_a = await system_a.resolve_async(context.db)
        strands_b, proteins_b = await system_b.resolve_async(context.db)
        if proteins_a or proteins_b:
            raise ValueError("the sequence systems must contain DNA only")
        centerline, sequence = duplex_inputs(strands_a, strands_b)
        centerline_file = FileStack.from_string(centerline, "fusion_centerline.xyz")
        sequence_file = FileStack.from_string(sequence, "fusion_sequence.txt")
        await context.db.save(centerline_file)
        await context.db.save(sequence_file)
        options = XYZToOxdnaInput(centerline=centerline_file, closed=False,
                                  double_stranded=True, sequence=sequence_file, seed=0)
        output = await xyz_to_oxdna(options, **kwargs)
        result = _child_result(output, TacoConversionResult, "xyz_to_oxdna")
        if runner is None:
            return result
        runner.result = result
        runner.files.extend([centerline_file, *list(result.files)])
        return runner.succeed()
    except Exception as exc:
        if runner is None:
            raise
        runner.error(str(exc))
        return runner.fail(str(exc))