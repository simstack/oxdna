from pathlib import Path

from simstack.core.context import context
from simstack.core.node import node

from oxdna.models.biomolecular_sequences import BioMolecularSequenceSystem
from oxdna.models.build_complex import BuildComplexResult, BuildComplexSettings
from oxdna.nodes._helpers import _saved
from oxdna.util.archive import pack_directory
from oxdna.util.build_complex import prepare_complex, run_annealing


@node
async def build_complex(
    system: BioMolecularSequenceSystem,
    settings: BuildComplexSettings,
    **kwargs,
) -> BuildComplexResult:
    """Align DNA sequences, create mutual restraints and relax by temperature annealing.

    SimstackResult:
        result (BuildComplexResult): Final oxDNA configuration and complete run archive.
    """
    node_runner = kwargs.get("node_runner")
    try:
        if system.protein_ids:
            raise ValueError("the sequence system must contain DNA only; protein references are not allowed")
        strands, proteins = await system.resolve_async(context.db)
        if proteins:
            raise ValueError("the sequence system must contain DNA only; proteins were resolved")

        unique_strands = []
        seen_ids = set()
        for strand in strands:
            if strand.id in seen_ids:
                continue
            seen_ids.add(strand.id)
            unique_strands.append(strand)

        work = Path.cwd() / "build_complex"
        prepared = prepare_complex(work, unique_strands, settings)
        if node_runner is not None:
            node_runner.info(
                f"Running {len(prepared['temperatures_C'])} annealing stages with "
                f"{len(prepared['pairs'])} complementary restraints"
            )
        program = context.resource_config.get_program("build_complex")
        final_configuration = run_annealing(
            prepared,
            settings,
            program["run_command"],
        )
        contact_report = prepared["contact_report"]
        if node_runner is not None:
            node_runner.info(
                f"Realized {contact_report['realized_count']} of "
                f"{contact_report['selected_count']} alignment contacts "
                f"at step {contact_report['observed_step']}"
            )

        folder_file = pack_directory(work)
        await context.db.save(folder_file)
        configuration_file = await _saved(final_configuration)
        result = BuildComplexResult(
            system_name=settings.name,
            selected_pair_count=len(prepared["pairs"]),
            realized_pair_count=contact_report["realized_count"],
            temperatures_C=prepared["temperatures_C"],
            strand_pairs=prepared["strand_pairs"],
            configuration=configuration_file,
            folder=folder_file,
        )
        if node_runner is None:
            return result
        node_runner.result = result
        return node_runner.succeed()
    except Exception as exc:
        if node_runner is None:
            raise
        node_runner.error(str(exc))
        return node_runner.fail(error_message=str(exc))