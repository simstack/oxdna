from pathlib import Path
import json
from math import isfinite
import shutil
import subprocess
from tempfile import TemporaryDirectory

from Bio.PDB import PDBParser
import pandas as pd

from simstack.core.context import context
from simstack.core.definitions import TaskStatus
from simstack.core.node import node
from simstack.core.simstack_result import SimstackResult
from simstack.models import FileStack
from simstack.models.charts_artifact import (
    AGChartAxisConfig,
    AGChartTitleConfig,
    AGLineSeriesConfig,
    ChartArtifactModel,
)
from simstack.models.simple_table import SimpleTable
from simstack.models.table_artifact import AGGridColumnDef, TableArtifactModel

from oxdna.models.biomolecular_sequences import BioMolecularSequenceSystem
from oxdna.models.biopython_records import StructureRecord
from oxdna.models.dna_alignment import DNAAlignmentResult
from oxdna.models.fusion_score import (
    OxdnaFusionScoreResult,
    OxdnaFusionScoreSettings,
    OxdnaFusionScoreSystem,
    OxdnaFusionScoreXInput,
)
from oxdna.models.system import OxdnaConfigurationResult
from oxdna.nodes.prepare_fusion import prepare_fusion
from oxdna.nodes._helpers import (
    _as_stack,
    _configuration_result,
    _fail_if_log,
    _saved,
)
from oxdna.part1_md import pair_energies as run_pair_energies
from oxdna.part1_md.decompose import decompose_pair_energies
from oxdna.util.archive import pack_directory, unpack_directory
from oxdna.util.biopython_structure import load_structure, save_structure
from oxdna.util.dna_alignment import make_structure_file
from oxdna.util.execution import QcFailed, finish_qc, run_oxdna
from oxdna.util.fusion_score import (
    convert_structure_to_oxdna,
    native_decomposition_context,
    native_overlap_pairs,
    parse_pair_energy_file,
    prepare_fusion_md_inputs,
    summarize_overlap_energies,
    sum_overlap_pair_energies,
)
from oxdna.util.fusion_pdb import reconstruct_fusion_pdb
from oxdna.util.oxdna_io import copy_seq_dep, read_configuration, read_topology, write_configuration, write_topology
from oxdna.util.sequence_parameters import (
    OXDNA2_SEQUENCE_PARAMETERS,
    SEQ_DEP_KEY,
    copy_bundled_sequence_parameters,
)
from taxcoxDNA.models.converters import OxdnaToPdbInput, TacoConversionResult
from taxcoxDNA.nodes.converters import oxdna_to_pdb
from taxcoxDNA.util.conversion import build_command

_FUSION_SCORE_MD_INFO_FILES = (
    "input",
    "error_conf.dat",
    "mutual_trap.txt",
    "start.dat",
    "sticky_bonds.dat",
    "sticky_pairs.op",
    "oxdna.log",
    "topology.top",
    OXDNA2_SEQUENCE_PARAMETERS,
)
_FUSION_SCORE_OUTPUT_INFO_FILES = (
    "all_pair_energies.dat",
    "dnanalysis.log",
    "input_analysis",
    "sticky_*",
    "energy_split.dat",
    "prepare.json",
    "fusion_bond_energy.csv",
    "fusion_bond_energy_per_frame.csv",
    "fusion_decomposition_qc.json",
)


def _settings_values(settings):
    return {
        "name": settings.name,
        "salt_M": settings.salt_M,
        "temperature_C": settings.temperature_C,
        "md_backend": settings.md_backend.value,
        "fusion_steps": settings.fusion_steps,
        "trap_stiffness": settings.trap_stiffness,
        "trap_r0": settings.trap_r0,
        "print_conf_interval": settings.print_conf_interval,
        "discard_fraction": settings.discard_fraction,
        "stop_on_qc_fail": settings.stop_on_qc_fail,
    }


def _fusion_decomposition_context(system):
    return {
        key: getattr(system, key)
        for key in (
            "partner_a_strands",
            "partner_b_strands",
            "sticky_strand_a",
            "sticky_strand_b",
            "sticky_length_a",
            "sticky_length_b",
            "duplex_a_ids",
            "duplex_b_ids",
            "duplex_a_3end",
            "duplex_b_3end",
        )
    }


def _fail(node_runner, error):
    if node_runner is None:
        raise error
    node_runner.error(str(error))
    return node_runner.fail(str(error))


def _reset_work_directory(work):
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)


async def _pdb_conversion_file(conversion):
    files = [await _as_stack(file_id) for file_id in conversion.files.elements]
    pdb_files = [file for file in files if (file.name or "").lower().endswith(".pdb")]
    if len(pdb_files) != 1:
        raise ValueError(f"oxDNA-to-PDB conversion produced {len(pdb_files)} PDB files; expected one")
    return pdb_files[0]


async def _collect_fusion_md_info_files(node_runner, folder):
    if node_runner is None:
        return
    try:
        await node_runner.make_info_files(*_FUSION_SCORE_MD_INFO_FILES, cwd=folder)
    except Exception as exc:
        node_runner.error(f"Could not collect fusion_score_md info files: {exc}")


def _publish_fusion_md_native_files(node_runner, topology, configuration):
    if node_runner is None:
        return
    topology_copy = topology.parent / "final.top"
    configuration_copy = configuration.parent / "final.dat"
    shutil.copyfile(topology, topology_copy)
    shutil.copyfile(configuration, configuration_copy)
    node_runner.files.extend([
        FileStack.from_local_file(topology_copy, in_memory=True),
        FileStack.from_local_file(configuration_copy, in_memory=True),
    ])


async def _collect_fusion_score_output_info_files(node_runner, folder):
    if node_runner is None:
        return
    try:
        await node_runner.make_info_files(*_FUSION_SCORE_OUTPUT_INFO_FILES, cwd=folder)
    except Exception as exc:
        node_runner.error(f"Could not collect fusion_score_output info files: {exc}")


async def _save_fusion_score_output_table(node_runner, folder):
    table_path = folder / "fusion_overlap_energy_per_frame.csv"
    if not table_path.is_file():
        raise FileNotFoundError(f"{table_path.name} was not found in the fusion score archive")
    data = pd.read_csv(table_path)
    if data.empty:
        raise ValueError(f"{table_path.name} contains no per-frame energies")
    table = TableArtifactModel(
        parent_id=node_runner.task_id,
        columns_defs=[
            AGGridColumnDef(field=str(column), headerName=str(column))
            for column in data.columns
        ],
        row_data=data.to_dict(orient="records"),
    )
    await context.db.save(table)


async def _save_fusion_decomposition_table(node_runner, data):
    table = TableArtifactModel(
        parent_id=node_runner.task_id,
        columns_defs=[
            AGGridColumnDef(field=str(column), headerName=str(column))
            for column in data.columns
        ],
        row_data=data.to_dict(orient="records"),
    )
    await context.db.save(table)


async def _save_fusion_decomposition(node_runner, folder):
    prepare_path = folder / "prepare.json"
    pair_energy_path = folder / "all_pair_energies.dat"
    if not prepare_path.is_file() or not pair_energy_path.is_file():
        return
    preparation = json.loads(prepare_path.read_text())
    if not preparation.get("partner_a_strands") or not preparation.get("partner_b_strands"):
        return

    topology = read_topology(folder / "topology.top")
    pair_data, steps = parse_pair_energy_file(pair_energy_path)
    per_frame, summary, qc = decompose_pair_energies(
        pair_data, steps, topology, preparation, folder / "energy_split.dat"
    )
    frame_path = folder / "fusion_bond_energy_per_frame.csv"
    summary_path = folder / "fusion_bond_energy.csv"
    qc_path = folder / "fusion_decomposition_qc.json"
    per_frame.to_csv(frame_path, index=False)
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    qc_path.write_text(json.dumps(qc, indent=2) + "\n")

    if node_runner is not None:
        await _save_fusion_decomposition_table(node_runner, per_frame)
        await _save_fusion_decomposition_table(node_runner, pd.DataFrame(summary))
        for path in (frame_path, summary_path, qc_path):
            node_runner.files.append(FileStack.from_local_file(path, in_memory=True))


def _fusion_score_final_configuration(folder):
    for filename in ("last_conf.dat", "last_config.dat"):
        configuration = folder / filename
        if configuration.is_file():
            return configuration
    raise FileNotFoundError("last_conf.dat or last_config.dat was not found in the fusion score archive")


async def _save_fusion_md_energy_chart(node_runner, folder):
    if node_runner is None:
        return
    try:
        dt = None
        with (folder / "input").open() as md_input:
            for line in md_input:
                key, _, value = line.partition("#")[0].partition("=")
                if key.strip() == "dt":
                    dt = float(value)
                    break
        if dt is None or not isfinite(dt) or dt <= 0:
            raise ValueError("input must define a positive finite dt")

        data = []
        with (folder / "energy.dat").open() as energy_file:
            for line in energy_file:
                fields = line.partition("#")[0].split()
                if not fields:
                    continue
                time, potential, kinetic, total = map(float, fields[:4])
                step = time / dt
                if not all(map(isfinite, (step, potential, kinetic, total))):
                    raise ValueError("energy.dat contains non-finite values")
                data.append({
                    "step": round(step),
                    "potential": potential,
                    "kinetic": kinetic,
                    "total": total,
                })
        if not data:
            raise ValueError("energy.dat has no energy samples")

        chart = ChartArtifactModel(
            parent_id=node_runner.task_id,
            title=AGChartTitleConfig(text="Fusion MD energy"),
            data=data,
            series=[
                AGLineSeriesConfig(
                    xKey="step", yKey=key, title=f"{key.title()} energy",
                    data=[{"step": row["step"], key: row[key]} for row in data],
                )
                for key in ("potential", "kinetic", "total")
            ],
            axes=[
                AGChartAxisConfig(type="number", position="bottom", title="MD step"),
                AGChartAxisConfig(
                    type="number", position="left", title="Energy per particle (oxDNA units)"
                ),
            ],
        )
        await context.db.save(chart)
    except Exception as exc:
        node_runner.error(f"Could not save fusion_score_md energy chart: {exc}")


async def _collect_fusion_md_structure(node_runner, topology, configuration):
    if node_runner is None:
        return
    try:
        with TemporaryDirectory(prefix="fusion_md_pdb_") as temporary:
            work = Path(temporary)
            staged_configuration = work / configuration.name
            shutil.copyfile(configuration, staged_configuration)
            command = build_command("oxDNA_PDB.py", [
                topology.resolve(), staged_configuration, "53", "--uniform-residue-names",
            ])
            conversion = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=3600)
            if conversion.returncode:
                raise ValueError(conversion.stderr.strip() or f"tacoxDNA exited {conversion.returncode}")
            pdb = staged_configuration.with_suffix(staged_configuration.suffix + ".pdb")
            structure = PDBParser(PERMISSIVE=False, QUIET=True).get_structure("fusion_md_final", pdb)
            if not any(structure.get_atoms()):
                raise ValueError("tacoxDNA produced an empty structure")
            reconstruct_fusion_pdb(
                structure,
                read_topology(topology),
                configuration,
            )
            structure_file = make_structure_file(structure, "fusion_md_final.pdb")
            node_runner.structure = await save_structure(context.db, structure)
            node_runner.files.append(structure_file)
    except Exception as exc:
        node_runner.error(f"Could not collect fusion_score_md final structure: {exc}")


def _child_result(value, expected_type, stage):
    if isinstance(value, SimstackResult):
        if value.status not in (TaskStatus.COMPLETED, TaskStatus.RECOVERED):
            detail = value.error_message or f"status {value.status.value}"
            raise RuntimeError(f"{stage} failed: {detail}")
        value = getattr(value, "result", None)
    if not isinstance(value, expected_type):
        raise RuntimeError(f"{stage} did not return a {expected_type.__name__}")
    return value


@node
async def fusion_score_convert(
    alignment: DNAAlignmentResult,
    settings: OxdnaFusionScoreSettings,
    **kwargs,
) -> OxdnaFusionScoreSystem:
    """Convert an alignment structure and its overlap rows to oxDNA inputs."""
    node_runner = kwargs.get("node_runner")
    try:
        structure = await load_structure(context.db, alignment.structure)
        topology, configuration, pairs, box_size = convert_structure_to_oxdna(
            structure, alignment.pair_table.row
        )
        partner_a_strands = list(alignment.partner_a_strands)
        partner_b_strands = list(alignment.partner_b_strands)
        duplex_a_ids = sorted({int(pair[0]) for pair in pairs})
        duplex_b_ids = sorted({int(pair[1]) for pair in pairs})
        sticky_strand_a = int(topology["strand"][duplex_a_ids[0]])
        sticky_strand_b = int(topology["strand"][duplex_b_ids[0]])
        work = Path.cwd() / "fusion_score_convert"
        work.mkdir(parents=True, exist_ok=True)
        topology_path = work / "topology.top"
        configuration_path = work / "start.dat"
        seq_dep_path = copy_bundled_sequence_parameters(work / OXDNA2_SEQUENCE_PARAMETERS)
        write_topology(topology, topology_path)
        write_configuration(configuration_path, configuration, box_size)
        result = OxdnaFusionScoreSystem(
            name=settings.name,
            topology=await _saved(topology_path),
            configuration=await _saved(configuration_path),
            seq_dep_file=await _saved(seq_dep_path),
            overlap_pairs=[list(pair) for pair in pairs],
            box_size=box_size,
            partner_a_strands=partner_a_strands,
            partner_b_strands=partner_b_strands,
            sticky_strand_a=sticky_strand_a,
            sticky_strand_b=sticky_strand_b,
            sticky_length_a=len(duplex_a_ids),
            sticky_length_b=len(duplex_b_ids),
            duplex_a_ids=duplex_a_ids,
            duplex_b_ids=duplex_b_ids,
        )
        if node_runner is not None:
            node_runner.files.extend([
                FileStack.from_local_file(topology_path, in_memory=True),
                FileStack.from_local_file(configuration_path, in_memory=True),
                FileStack.from_local_file(seq_dep_path, in_memory=True),
            ])
        return result
    except Exception as exc:
        return _fail(node_runner, exc)


@node
async def fusion_score_md(
    system: OxdnaFusionScoreSystem,
    settings: OxdnaFusionScoreSettings,
    **kwargs,
) -> SimstackResult:
    """Run mutual-trap oxDNA MD for the complementary overlap pairs.

    SimstackResult:
        result (OxdnaConfigurationResult): Final oxDNA configuration and run archive.
        structure (StructureRecord): Atomistic reconstruction of the final MD frame, when available.
        files (List[FileStack]): Native final.top and final.dat plus the reconstructed PDB, when available.
    """
    node_runner = kwargs["node_runner"]
    work = Path.cwd() / "fusion_score_md"
    out = work / "fusion"
    try:
        _reset_work_directory(work)
        inputs = work / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        topology_stack = await _as_stack(system.topology)
        configuration_stack = await _as_stack(system.configuration)
        topology_path = topology_stack.get(local_dir=inputs)
        configuration_path = configuration_stack.get(local_dir=inputs)
        topology = read_topology(topology_path)
        configuration = read_configuration(configuration_path)[1]
        seq_dep_stack = await _as_stack(system.seq_dep_file)
        seq_dep_path = seq_dep_stack.get(local_dir=inputs)
        prepare_fusion_md_inputs(
            out,
            topology,
            configuration,
            system.overlap_pairs,
            system.box_size,
            _settings_values(settings),
            seq_dep_path,
            decomposition_context=_fusion_decomposition_context(system),
        )
        code = run_oxdna(out)
        if code != 0:
            raise RuntimeError(f"oxDNA exited {code}")
        failed = _fail_if_log(out, seq_dep_path.name, node_runner)
        if failed is not None:
            return failed
        last_configuration = out / "last_conf.dat"
        if not last_configuration.is_file():
            raise ValueError("last_conf.dat was not written")
        if not (out / "trajectory.dat").is_file():
            raise ValueError("trajectory.dat was not written")
        qc = finish_qc(out, out / seq_dep_path.name, settings.stop_on_qc_fail)
        result = await _configuration_result(settings.name, out, qc, last_configuration)
        _publish_fusion_md_native_files(node_runner, out / "topology.top", last_configuration)
        await _save_fusion_md_energy_chart(node_runner, out)
        await _collect_fusion_md_structure(node_runner, out / "topology.top", last_configuration)
        node_runner.result = result
        return node_runner.succeed()
    except QcFailed as exc:
        return _fail(node_runner, exc)
    except Exception as exc:
        return _fail(node_runner, exc)
    finally:
        await _collect_fusion_md_info_files(node_runner, out)


@node
async def fusion_score_pair_energies(
    system: OxdnaFusionScoreSystem,
    settings: OxdnaFusionScoreSettings,
    md: OxdnaConfigurationResult,
    **kwargs,
) -> OxdnaFusionScoreResult:
    """Run DNAnalysis and sum the mapped complementary overlap-pair energies."""
    node_runner = kwargs.get("node_runner")
    work = Path.cwd() / "fusion_score_pair_energies"
    try:
        _reset_work_directory(work)
        inputs = work / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        seq_dep_stack = await _as_stack(system.seq_dep_file)
        seq_dep_path = seq_dep_stack.get(local_dir=inputs)
        md_folder = await _as_stack(md.folder)
        run = unpack_directory(md_folder, work / "unpacked")
        spec = {
            "name": settings.name,
            "salt_M": settings.salt_M,
            "temperature_C": settings.temperature_C,
            "seq_dep_key": SEQ_DEP_KEY,
            "seq_dep_file": seq_dep_path.name,
            "oxdna": {
                "seq_dep_key": SEQ_DEP_KEY,
                "seq_dep_file": seq_dep_path.name,
            },
            "md": {"discard_fraction": settings.discard_fraction},
            "_dir": inputs,
        }
        copy_seq_dep(spec, run)
        code = run_pair_energies.main(spec, run)
        if code != 0:
            raise RuntimeError(f"DNAnalysis exited {code}")
        pair_energy_path = run / "all_pair_energies.dat"
        if not pair_energy_path.is_file():
            raise ValueError("DNAnalysis did not produce all_pair_energies.dat")
        pair_data, steps = parse_pair_energy_file(pair_energy_path)
        per_frame = sum_overlap_pair_energies(pair_data, steps, system.overlap_pairs)
        summary_rows = summarize_overlap_energies(per_frame)
        summary = SimpleTable(name="DNA fusion overlap pair energies")
        summary.add_column("quantity", "string")
        summary.add_column("mean", "number")
        summary.add_column("sem", "number")
        for row in summary_rows:
            summary.add_row(row)
        await context.db.save(summary)
        per_frame_path = run / "fusion_overlap_energy_per_frame.csv"
        pd.DataFrame(per_frame).to_csv(per_frame_path, index=False)
        (run / "fusion_overlap_energy_summary.json").write_text(
            json.dumps(summary_rows, indent=2) + "\n"
        )
        qc_path = run / "qc.json"
        qc_path.write_text(json.dumps({
            "step": "fusion_score_pair_energies",
            "status": "ok",
            "frames": len(per_frame),
            "overlap_pairs": len(system.overlap_pairs),
        }, indent=2) + "\n")
        finish_qc(run, run / seq_dep_path.name, settings.stop_on_qc_fail)
        archive = pack_directory(run)
        await context.db.save(archive)
        result = OxdnaFusionScoreResult(
            system_name=settings.name,
            md=md,
            summary=summary,
            folder=archive,
        )
        if node_runner is not None:
            node_runner.files.append(archive)
        return result
    except QcFailed as exc:
        return _fail(node_runner, exc)
    except Exception as exc:
        return _fail(node_runner, exc)


async def _present_fusion_score_output(score, node_runner):
    work = Path.cwd() / "fusion_score_output"
    folder = None
    try:
        _reset_work_directory(work)
        archive = await _as_stack(score.folder)
        folder = unpack_directory(archive, work / "unpacked")
        topology = folder / "topology.top"
        if not topology.is_file():
            raise FileNotFoundError("topology.top was not found in the fusion score archive")
        configuration = _fusion_score_final_configuration(folder)
        await _save_fusion_score_output_table(node_runner, folder)
        await _collect_fusion_md_structure(node_runner, topology, configuration)
        await _save_fusion_decomposition(node_runner, folder)
        return score
    finally:
        if folder is not None:
            await _collect_fusion_score_output_info_files(node_runner, folder)


@node
async def fusion_score_output(
    score: OxdnaFusionScoreResult,
    **kwargs,
) -> OxdnaFusionScoreResult:
    """Present the archived fusion score without rerunning either analysis stage.

    The final oxDNA frame is reconstructed as a PDB/StructureRecord, the
    per-frame overlap energies are shown as a task-linked table artifact, and
    the archive's DNAnalysis diagnostics are attached to the task.
    """
    node_runner = kwargs.get("node_runner")
    try:
        return await _present_fusion_score_output(score, node_runner)
    except Exception as exc:
        return _fail(node_runner, exc)


@node
async def oxdna_fusion_score(
    system_a: BioMolecularSequenceSystem,
    system_b: BioMolecularSequenceSystem,
    settings: OxdnaFusionScoreSettings,
    **kwargs,
) -> OxdnaFusionScoreResult:
    """Prepare two sequence systems, then run fusion MD and overlap scoring.

    The score is the mean summed energy of the complementary pairs listed in
    the prepared fusion pair table, in oxDNA energy units, not a binding free
    energy or the energy of every contact between the original partners. The
    archived run includes per-frame totals and all eight pair-energy terms. MD
    uses mutual traps; DNAnalysis reports intrinsic pair energies without trap
    work.

    Conversion supports single-model DNA structures with P, C1', and N1/N9
    anchors and at least two residues per chain. It estimates coarse-grained
    base frames rather than reconstructing an atomistic structure.

    SimstackResult:
        result (OxdnaFusionScoreResult): Overlap energy summary and archived run.
        files (List[FileStack]): Downloadable complete DNAnalysis run archive.
    """
    node_runner = kwargs.get("node_runner")
    try:
        prepared = await prepare_fusion(system_a, system_b, **kwargs)
        alignment = _child_result(prepared, DNAAlignmentResult, "prepare_fusion")
        conversion = await fusion_score_convert(alignment, settings, **kwargs)
        converted = _child_result(conversion, OxdnaFusionScoreSystem, "fusion_score_convert")
        md_output = await fusion_score_md(converted, settings, **kwargs)
        md = _child_result(md_output, OxdnaConfigurationResult, "fusion_score_md")
        energy_output = await fusion_score_pair_energies(converted, settings, md, **kwargs)
        result = _child_result(energy_output, OxdnaFusionScoreResult, "fusion_score_pair_energies")
        output = await fusion_score_output(result, **kwargs)
        result = _child_result(output, OxdnaFusionScoreResult, "fusion_score_output")
        if node_runner is not None:
            node_runner.result = result
            node_runner.files.append(result.folder)
            return node_runner.succeed()
        return result
    except Exception as exc:
        return _fail(node_runner, exc)


@node
async def oxdna_fusion_score_x(
    files: OxdnaFusionScoreXInput,
    settings: OxdnaFusionScoreSettings,
    **kwargs,
) -> OxdnaFusionScoreResult:
    """Score uploaded native oxDNA files and attach their tacoxDNA PDB conversion.

    The native topology and configuration are used unchanged for MD and energy
    analysis. The configured sticky sequences map the complementary particle
    pairs; the PDB is provided as a downloadable structure artifact.

    SimstackResult:
        result (OxdnaFusionScoreResult): Overlap energy summary and archived run.
        files (List[FileStack]): Downloadable structure PDB and complete DNAnalysis archive.
    """
    node_runner = kwargs.get("node_runner")
    try:
        work = Path.cwd() / "fusion_score_x"
        _reset_work_directory(work)
        inputs = work / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        topology_stack = await _as_stack(files.topology)
        configuration_stack = await _as_stack(files.configuration)
        topology_path = topology_stack.get(local_dir=inputs)
        configuration_path = configuration_stack.get(local_dir=inputs)
        topology = read_topology(topology_path)
        box, configuration = read_configuration(configuration_path)
        pairs, box_size = native_overlap_pairs(topology, box, configuration, files)

        seq_dep_path = copy_bundled_sequence_parameters(inputs / OXDNA2_SEQUENCE_PARAMETERS)
        decomposition = native_decomposition_context(topology, box, configuration, files)
        system = OxdnaFusionScoreSystem(
            name=settings.name,
            topology=topology_stack,
            configuration=configuration_stack,
            seq_dep_file=await _saved(seq_dep_path),
            overlap_pairs=[list(pair) for pair in pairs],
            box_size=box_size,
            **decomposition,
        )
        await context.db.save(system)

        pdb_output = await oxdna_to_pdb(
            OxdnaToPdbInput(topology=topology_stack, configuration=configuration_stack),
            **kwargs,
        )
        pdb_conversion = _child_result(pdb_output, TacoConversionResult, "oxDNA-to-PDB conversion")
        pdb_file = await _pdb_conversion_file(pdb_conversion)
        if node_runner is not None:
            node_runner.files.append(pdb_file)

        md_output = await fusion_score_md(system, settings, **kwargs)
        md = _child_result(md_output, OxdnaConfigurationResult, "fusion_score_md")
        energy_output = await fusion_score_pair_energies(system, settings, md, **kwargs)
        result = _child_result(energy_output, OxdnaFusionScoreResult, "fusion_score_pair_energies")
        output = await fusion_score_output(result, **kwargs)
        result = _child_result(output, OxdnaFusionScoreResult, "fusion_score_output")
        if node_runner is not None:
            node_runner.result = result
            node_runner.files.append(result.folder)
            return node_runner.succeed()
        return result
    except Exception as exc:
        return _fail(node_runner, exc)