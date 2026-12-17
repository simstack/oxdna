import ast
import base64
import hashlib
import io
import json
import lzma
import shutil
import subprocess
import sys
from importlib import import_module
from itertools import permutations
from math import isclose
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from Bio.PDB import PDBParser
import numpy as np
from odmantic import ObjectId
import pandas as pd
import pytest
from pydantic import BaseModel
from simstack.core.definitions import TaskStatus
from simstack.core.node_runner import NodeRunner
from simstack.core.simstack_result import SimstackResult
from simstack.models.charts_artifact import ChartArtifactModel
from simstack.models.simple_table import SimpleTable
from simstack.models.table_artifact import TableArtifactModel

from oxdna.models.biomolecular_sequences import NucleicAcidStrand
from oxdna.models.biopython_records import ChainRecord, StructureRecord
from oxdna.models.fusion_score import (
    OxdnaFusionScoreResult,
    OxdnaFusionScoreSettings,
    OxdnaFusionScoreSystem,
)
from oxdna.models.system import OxdnaConfigurationResult
from oxdna.nodes.oxdna_fusion_score import (
    _child_result,
    _collect_fusion_md_info_files,
    _collect_fusion_md_structure,
    _publish_fusion_md_native_files,
)
from oxdna.nodes.prepare_fusion import _prepare_fusion_outputs
from oxdna.util.archive import pack_directory
from oxdna.util.dna_alignment import align_dna_strands, alignment_rows, build_dna_structure
from oxdna.util.fusion_pdb import _unwrap_strand
from oxdna.util.prepare_fusion import prepare_fusion_structure
from oxdna.util.oxdna_io import (
    TERMS,
    backbone_sites,
    read_topology,
    write_configuration,
    write_topology,
)
from oxdna.util.fusion_score import (
    convert_structure_to_oxdna,
    parse_pair_energy_file,
    prepare_fusion_md_inputs,
    sum_overlap_pair_energies,
)
from oxdna.util.sequence_parameters import (
    OXDNA2_SEQUENCE_PARAMETERS,
    SEQ_DEP_KEY,
    copy_bundled_sequence_parameters,
)


def test_fusion_score_accepts_two_systems_and_prepares_before_conversion():
    module = import_module("oxdna.nodes.oxdna_fusion_score")
    source = Path(module.__file__).read_text(encoding="utf-8")
    parsed = ast.parse(source)
    orchestrator = next(
        node for node in parsed.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "oxdna_fusion_score"
    )

    inputs = [argument for argument in orchestrator.args.args if argument.arg != "kwargs"]
    assert [argument.arg for argument in inputs] == ["system_a", "system_b", "settings"]
    assert [ast.unparse(argument.annotation) for argument in inputs[:2]] == [
        "BioMolecularSequenceSystem",
        "BioMolecularSequenceSystem",
    ]

    calls = []

    class CallVisitor(ast.NodeVisitor):
        def visit_Call(self, call):
            if isinstance(call.func, ast.Name):
                calls.append(call.func.id)
            self.generic_visit(call)

    CallVisitor().visit(orchestrator)
    stages = [
        call for call in calls
        if call in {
            "prepare_fusion",
            "fusion_score_convert",
            "fusion_score_md",
            "fusion_score_pair_energies",
            "fusion_score_output",
        }
    ]
    assert stages == [
        "prepare_fusion",
        "fusion_score_convert",
        "fusion_score_md",
        "fusion_score_pair_energies",
        "fusion_score_output",
    ]
    pipeline = [
        call for call in calls
        if call in {
            "prepare_fusion",
            "fusion_score_convert",
            "fusion_score_md",
            "fusion_score_pair_energies",
            "fusion_score_output",
            "_child_result",
        }
    ]
    assert pipeline == [
        "prepare_fusion",
        "_child_result",
        "fusion_score_convert",
        "_child_result",
        "fusion_score_md",
        "_child_result",
        "fusion_score_pair_energies",
        "_child_result",
        "fusion_score_output",
        "_child_result",
    ]
    stage_calls = [
        call for call in ast.walk(orchestrator)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id in stages
    ]
    assert len(stage_calls) == len(stages)
    assert all(
        any(keyword.arg is None and keyword.value.id == "kwargs" for keyword in call.keywords)
        for call in stage_calls
    )
    prepare_call = next(
        call for call in ast.walk(orchestrator)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "prepare_fusion"
    )
    assert [argument.id for argument in prepare_call.args] == ["system_a", "system_b"]


def test_native_fusion_score_workflow_presents_output_after_pair_scoring():
    module = import_module("oxdna.nodes.oxdna_fusion_score")
    parsed = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    workflow = next(
        node for node in parsed.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "oxdna_fusion_score_x"
    )
    calls = [
        call.func.id for call in ast.walk(workflow)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    ]
    assert calls.index("fusion_score_pair_energies") < calls.index("fusion_score_output")


def test_fusion_score_md_collects_info_files_in_finally():
    module = import_module("oxdna.nodes.oxdna_fusion_score")
    parsed = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    md_node = next(
        node for node in parsed.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "fusion_score_md"
    )

    assert any(
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Await)
        and isinstance(statement.value.value, ast.Call)
        and isinstance(statement.value.value.func, ast.Name)
        and statement.value.value.func.id == "_collect_fusion_md_info_files"
        for try_node in ast.walk(md_node)
        if isinstance(try_node, ast.Try)
        for statement in try_node.finalbody
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("present_files", "expected_files"),
    [
        (
            {
                "input",
                "error_conf.dat",
                "mutual_trap.txt",
                "start.dat",
                "sticky_bonds.dat",
                "sticky_pairs.op",
                "oxdna.log",
                "topology.top",
                OXDNA2_SEQUENCE_PARAMETERS,
            },
            {
                "input",
                "error_conf.dat",
                "mutual_trap.txt",
                "start.dat",
                "sticky_bonds.dat",
                "sticky_pairs.op",
                "oxdna.log",
                "topology.top",
                OXDNA2_SEQUENCE_PARAMETERS,
            },
        ),
        (
            {"input", "start.dat", "oxdna.log"},
            {"input", "start.dat", "oxdna.log"},
        ),
    ],
    ids=["complete-output", "partial-failure-output"],
)
async def test_fusion_score_md_collects_available_info_files(
    tmp_path, present_files, expected_files
):
    for filename in present_files:
        (tmp_path / filename).write_text(f"diagnostic: {filename}\n")
    node_runner = NodeRunner(name="fusion_score_md", task_id="test-task")

    await _collect_fusion_md_info_files(node_runner, tmp_path)

    assert {file_stack.name for file_stack in node_runner.info_files} == expected_files


@pytest.mark.asyncio
@pytest.mark.parametrize("final_name", ["last_conf.dat", "last_config.dat"])
async def test_fusion_score_output_presents_archived_frame_and_table(tmp_path, monkeypatch, final_name):
    module = import_module("oxdna.nodes.oxdna_fusion_score")
    save = AsyncMock(side_effect=lambda model: model.model_dump_doc())
    monkeypatch.setattr(module, "context", SimpleNamespace(db=SimpleNamespace(save=save)))
    monkeypatch.setattr(
        module.FileStack,
        "get",
        lambda file_stack, local_dir=None: file_stack.get_raw(None, local_dir),
    )

    topology, initial, _, box = convert_structure_to_oxdna(*prepare_fusion_structure(
        [strand("a_long", "AAAACCCC"), strand("a_short", "GGGG")],
        [strand("b_long", "TTTTGGGG"), strand("b_short", "CCCC")],
    ))
    run = tmp_path / "fusion"
    run.mkdir()
    write_topology(topology, run / "topology.top")
    write_configuration(run / "start.dat", initial, box)
    final = initial.copy()
    final[np.asarray(topology["strand"]) == 1, 0] += 2
    write_configuration(run / final_name, final, box, t=1000)
    pd.DataFrame([
        {"step": 0, "E_overlap": -1.5},
        {"step": 100, "E_overlap": -2.0},
    ]).to_csv(run / "fusion_overlap_energy_per_frame.csv", index=False)
    for filename in (
        "all_pair_energies.dat",
        "dnanalysis.log",
        "input_analysis",
        "sticky_bonds.dat",
        "sticky_pairs.op",
    ):
        (run / filename).write_text(f"diagnostic: {filename}\n")
    archive = pack_directory(run)
    placeholder = tmp_path / "placeholder.dat"
    placeholder.write_text("placeholder\n")
    file_stack = module.FileStack.from_local_file(placeholder, in_memory=True)
    md = OxdnaConfigurationResult(
        system_name="test",
        step="1000",
        qc_status="ok",
        problems=[],
        warnings=[],
        oxdna_version="test",
        seq_dep_sha256="test",
        folder=file_stack,
        configuration=file_stack,
    )
    score = OxdnaFusionScoreResult(
        system_name="test",
        md=md,
        summary=SimpleTable(name="summary"),
        folder=archive,
    )
    task_id = ObjectId()
    runner = NodeRunner(name="fusion_score_output", task_id=task_id)
    monkeypatch.chdir(tmp_path)

    result = await module._present_fusion_score_output(score, runner)

    assert result is score
    assert isinstance(runner.structure, StructureRecord)
    assert runner.files[0].name == "fusion_md_final.pdb"
    artifact = next(
        call.args[0] for call in save.await_args_list
        if isinstance(call.args[0], TableArtifactModel)
    )
    assert artifact.parent_id == task_id
    assert [column.field for column in artifact.columns_defs] == ["step", "E_overlap"]
    assert [column.headerName for column in artifact.columns_defs] == ["step", "E_overlap"]
    assert artifact.row_data == [
        {"step": 0, "E_overlap": -1.5},
        {"step": 100, "E_overlap": -2.0},
    ]
    assert {
        file.name for file in runner.info_files
    } >= {
        "all_pair_energies.dat",
        "dnanalysis.log",
        "input_analysis",
        "sticky_bonds.dat",
        "sticky_pairs.op",
    }

    parser = PDBParser(PERMISSIVE=False, QUIET=True)
    pdb_path = runner.files[0].get_raw(None, local_dir=tmp_path / "final_pdb")
    finished = parser.get_structure("final", pdb_path)
    archived_folder = tmp_path / "fusion_score_output" / "unpacked" / "tree" / "fusion"
    topology_data = read_topology(archived_folder / "topology.top")
    finished_chains = list(finished[0].get_chains())
    assert len(finished_chains) == len(topology_data["strands"])
    for chain, particle_ids in zip(finished_chains, topology_data["strands"].values()):
        residues = list(chain.get_residues())
        assert len(residues) == len(particle_ids)
        assert topology_data["n5"][particle_ids[0]] == -1
        assert topology_data["n3"][particle_ids[-1]] == -1
        for left, right in zip(residues, residues[1:]):
            assert 1.4 <= left["C3'"] - left["O3'"] <= 1.8
            assert 1.4 <= left["O3'"] - right["P"] <= 1.8
            assert 1.4 <= right["P"] - right["O5'"] <= 1.8

    start_runner = NodeRunner(name="fusion_score_output", task_id=ObjectId())
    await module._collect_fusion_md_structure(
        start_runner, archived_folder / "topology.top", archived_folder / "start.dat"
    )
    start_path = start_runner.files[0].get_raw(None, local_dir=tmp_path / "start_pdb")
    start = parser.get_structure("start", start_path)
    start_delta, final_delta = [
        structure[0]["A"][1]["C1'"].coord - structure[0]["B"][1]["C1'"].coord
        for structure in (start, finished)
    ]
    np.testing.assert_allclose(final_delta - start_delta, [2 * 8.518, 0, 0], atol=0.003)


@pytest.mark.asyncio
async def test_fusion_score_md_publishes_native_files_even_if_pdb_preview_fails(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    topology = run / "topology.top"
    configuration = run / "last_conf.dat"
    topology_bytes = b"3 1\n1 A 1 -1\n1 C 2 0\n1 G -1 1\n"
    configuration_bytes = b"t = 100\nb = 10 10 10\nE = 0 0 0\nframe bytes\n"
    topology.write_bytes(topology_bytes)
    configuration.write_bytes(configuration_bytes)
    runner = NodeRunner(name="fusion_score_md", task_id=ObjectId())

    _publish_fusion_md_native_files(runner, topology, configuration)
    await _collect_fusion_md_structure(
        runner, run / "missing.top", run / "missing.dat",
    )

    downloads = {file_stack.name: file_stack for file_stack in runner.files}
    assert set(downloads) == {"final.top", "final.dat"}
    assert downloads["final.top"].get_raw(None, local_dir=tmp_path / "topology")
    assert downloads["final.dat"].get_raw(None, local_dir=tmp_path / "configuration")
    assert (tmp_path / "topology" / "final.top").read_bytes() == topology_bytes
    assert (tmp_path / "configuration" / "final.dat").read_bytes() == configuration_bytes


def test_fusion_pdb_unwraps_strand_coordinates_across_periodic_boundary():
    class Atom:
        def __init__(self):
            self.coord = np.zeros(3)

    class Residue:
        def __init__(self):
            self.atom = Atom()

        def get_atoms(self):
            return [self.atom]

    residues = [Residue(), Residue()]
    configuration = np.zeros((2, 15))
    configuration[:, 0] = [9.8, 0.2]

    _unwrap_strand(residues, [0, 1], configuration, np.full(3, 10.0))

    np.testing.assert_allclose(residues[0].atom.coord, [0, 0, 0])
    np.testing.assert_allclose(residues[1].atom.coord, [10 * 8.518, 0, 0])


@pytest.fixture
def fusion_md_chart_db(monkeypatch):
    module = import_module("oxdna.nodes.oxdna_fusion_score")
    save = AsyncMock(side_effect=lambda chart: chart.model_dump_doc())
    monkeypatch.setattr(module, "context", SimpleNamespace(db=SimpleNamespace(save=save)))
    return module._save_fusion_md_energy_chart, save


@pytest.mark.asyncio
async def test_fusion_score_md_saves_energy_chart_for_node(tmp_path, fusion_md_chart_db):
    save_chart, save = fusion_md_chart_db
    task_id = ObjectId()
    node_runner = NodeRunner(name="fusion_score_md", task_id=task_id)
    (tmp_path / "input").write_text("# dt = 1\n dt = 0.007 # MD timestep\n")
    (tmp_path / "energy.dat").write_text(
        "# time potential kinetic total\n0.0 -2.00 0.25 -1.75\n\n"
        "6.9999999\t-2.50 0.50 -2.00 trailing-backend-info\n"
        "21.0 -1.25 0.75 -0.50\n"
    )

    await save_chart(node_runner, tmp_path)

    save.assert_awaited_once()
    chart = save.await_args.args[0]
    assert isinstance(chart, ChartArtifactModel)
    assert chart.model_dump_doc()["parent_id"] == task_id
    assert chart.data == [
        {"step": 0, "potential": -2.00, "kinetic": 0.25, "total": -1.75},
        {"step": 1000, "potential": -2.50, "kinetic": 0.50, "total": -2.00},
        {"step": 3000, "potential": -1.25, "kinetic": 0.75, "total": -0.50},
    ]
    assert all(type(row["step"]) is int for row in chart.data)
    assert [(axis.position, axis.type) for axis in chart.axes] == [
        ("bottom", "number"), ("left", "number"),
    ]
    assert [(series.xKey, series.yKey, series.title) for series in chart.series] == [
        ("step", "potential", "Potential energy"),
        ("step", "kinetic", "Kinetic energy"),
        ("step", "total", "Total energy"),
    ]
    for series in chart.series:
        assert series.data == [
            {"step": row["step"], series.yKey: row[series.yKey]} for row in chart.data
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("md_input", "energy"),
    [
        ("dt = 0.003\n", None),
        ("dt = 0.003\n", "# header only\n"),
        ("dt = 0.003\n", "0 -2 0.5\n"),
        ("dt = 0.003\n", "0 -2 nan -1.5\n"),
        ("dt = 0\n", "0 -2 0.5 -1.5\n"),
        ("steps = 1000\n", "0 -2 0.5 -1.5\n"),
    ],
    ids=["missing", "empty", "malformed", "nonfinite", "zero-dt", "missing-dt"],
)
async def test_fusion_score_md_skips_unusable_energy_chart(
    tmp_path, fusion_md_chart_db, md_input, energy, caplog
):
    save_chart, save = fusion_md_chart_db
    node_runner = NodeRunner(name="fusion_score_md", task_id=ObjectId())
    (tmp_path / "input").write_text(md_input)
    if energy is not None:
        (tmp_path / "energy.dat").write_text(energy)

    await save_chart(node_runner, tmp_path)

    save.assert_not_awaited()
    assert "Could not save fusion_score_md energy chart" in caplog.text


@pytest.mark.asyncio
async def test_fusion_score_md_collects_atomistic_final_frame(tmp_path, monkeypatch):
    module = import_module("oxdna.nodes.oxdna_fusion_score")
    save = AsyncMock(side_effect=lambda record: record.model_dump_doc())
    monkeypatch.setattr(module, "context", SimpleNamespace(db=SimpleNamespace(save=save)))
    topology, initial, _, box = convert_structure_to_oxdna(*prepare_fusion_structure(
        [strand("a_long", "AAAACCCC"), strand("a_short", "GGGG")],
        [strand("b_long", "TTTTGGGG"), strand("b_short", "CCCC")],
    ))
    topology_path = tmp_path / "topology.top"
    start_path = tmp_path / "start.dat"
    final_path = tmp_path / "last_conf.dat"
    write_topology(topology, topology_path)
    write_configuration(start_path, initial, box)
    final = initial.copy()
    final[np.asarray(topology["strand"]) == 1, 0] += 2
    write_configuration(final_path, final, box, t=1000)

    parser = PDBParser(PERMISSIVE=False, QUIET=True)
    outputs = []
    for path in (start_path, final_path):
        runner = NodeRunner(name="fusion_score_md", task_id=ObjectId())
        save.reset_mock()
        await module._collect_fusion_md_structure(runner, topology_path, path)

        assert isinstance(runner.structure, StructureRecord)
        assert runner.structure.model_count == 1
        assert save.await_args_list[0].args == (runner.structure,)
        assert sum(isinstance(call.args[0], ChainRecord) for call in save.await_args_list) == 4
        assert [file.name for file in runner.files] == ["fusion_md_final.pdb"]
        pdb_path = runner.files[0].get_raw(None, local_dir=tmp_path / path.stem)
        outputs.append(parser.get_structure(path.stem, pdb_path))
        assert not path.with_suffix(".dat.pdb").exists()

    start, finished = outputs
    assert [len(chain) for chain in finished.get_chains()] == [8, 4, 8, 4]
    start_delta, final_delta = [model[0]["A"][1]["C1'"].coord - model[0]["B"][1]["C1'"].coord
                                for model in (start, finished)]
    np.testing.assert_allclose(final_delta - start_delta, [2 * 8.518, 0, 0], atol=0.003)


@pytest.mark.asyncio
async def test_fusion_score_md_structure_failure_is_nonfatal(tmp_path, monkeypatch, caplog):
    module = import_module("oxdna.nodes.oxdna_fusion_score")
    save = AsyncMock()
    monkeypatch.setattr(module, "context", SimpleNamespace(db=SimpleNamespace(save=save)))
    runner = NodeRunner(name="fusion_score_md", task_id=ObjectId())

    await module._collect_fusion_md_structure(runner, tmp_path / "topology.top", tmp_path / "last_conf.dat")

    save.assert_not_awaited()
    assert not hasattr(runner, "structure")
    assert not runner.files
    assert "Could not collect fusion_score_md final structure" in caplog.text


class ChildPayload(BaseModel):
    value: int


def test_child_result_accepts_direct_and_successful_wrapped_payloads():
    payload = ChildPayload(value=3)

    assert _child_result(payload, ChildPayload, "child_stage") is payload
    wrapped = SimstackResult(status=TaskStatus.COMPLETED, result=payload)
    assert _child_result(wrapped, ChildPayload, "child_stage") is payload
    runner = NodeRunner(name="child_stage", task_id=ObjectId())
    runner.result = payload
    completed = runner.succeed()
    assert _child_result(completed, ChildPayload, "child_stage") is payload


@pytest.mark.parametrize("status", [TaskStatus.FAILED, TaskStatus.RUNNING])
def test_child_result_rejects_unsuccessful_wrappers(status):
    wrapped = SimstackResult(status=status, error_message="child error")

    with pytest.raises(RuntimeError, match="child_stage failed: child error"):
        _child_result(wrapped, ChildPayload, "child_stage")


@pytest.mark.parametrize("payload", [None, "wrong payload"])
def test_child_result_rejects_missing_or_wrong_wrapped_payload(payload):
    wrapped = SimstackResult(status=TaskStatus.COMPLETED, result=payload)

    with pytest.raises(RuntimeError, match="child_stage did not return a ChildPayload"):
        _child_result(wrapped, ChildPayload, "child_stage")


def strand(identifier, sequence):
    return NucleicAcidStrand(sequence_id=identifier, sequence=sequence, molecule_type="DNA")


def archived_fusion_case():
    fixture_dir = Path(__file__).parent / "fixtures"
    metadata = json.loads((fixture_dir / "fusion_case_6b11f1a798c8f24fa350789c.json").read_text())
    encoded = "".join((fixture_dir / metadata["structure"]).read_text().split())
    for patch in metadata.get("structure_patches", []):
        replacement = (
            "".join((fixture_dir / patch["file"]).read_text().split())
            if "file" in patch else patch.get("text", "")
        )
        offset = patch["offset"]
        encoded = encoded[:offset] + replacement + encoded[offset + patch["delete"]:]
    pdb_bytes = lzma.decompress(base64.b64decode(encoded))
    assert hashlib.sha256(pdb_bytes).hexdigest() == metadata["structure_sha256"]
    structure = PDBParser(QUIET=True).get_structure(
        metadata["run_id"], io.StringIO(pdb_bytes.decode("ascii")),
    )
    return metadata, structure


def run_oxdna_container(folder, executable, input_file):
    result = subprocess.run(
        [
            "docker", "run", "--rm", "--pull=never",
            "--mount", f"type=bind,source={folder.resolve()},target=/work",
            "--workdir", "/work", "--entrypoint", "/bin/sh", "oxdna:latest",
            "-c", f"{executable} {input_file}",
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, (
        f"{executable} {input_file} failed with {result.returncode}\n"
        f"stdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def oxdna_container_available():
    if shutil.which("docker") is None:
        return False
    try:
        result = subprocess.run(
            ["docker", "image", "inspect", "oxdna:latest"],
            capture_output=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def write_pair_energy_analysis(folder, trajectory_file, output_file, temperature, salt):
    (folder / "input_analysis").write_text(
        "backend = CPU\n"
        "verlet_skin = 0.2\n"
        "interaction_type = DNA2\n"
        "use_average_seq = false\n"
        f"{SEQ_DEP_KEY} = sequence.dat\n"
        f"salt_concentration = {salt}\n"
        f"T = {temperature}C\n"
        "topology = topology.top\n"
        f"trajectory_file = {trajectory_file}\n"
        "analysis_confs_to_skip = 0\n"
        "analysis_data_output_1 = {\n"
        f"    name = {output_file}\n"
        "    print_every = 1\n"
        "    col_1 = {\n"
        "        type = pair_energy\n"
        "    }\n"
        "}\n"
    )


def tacoxdna_axes(residue):
    ring_names = ("C2", "C4", "C5", "C6", "N1", "N3")
    ring = np.asarray([residue[name].get_coord() for name in ring_names])
    base = residue.resname[-1]
    atom_pairs = (
        (("N1", "C4"), ("C2", "N3"), ("C6", "C5"))
        if base in ("A", "G") else
        (("N3", "C6"), ("C2", "N1"), ("C4", "C5"))
    )
    a1 = sum(
        (residue[left].get_coord() - residue[right].get_coord() for left, right in atom_pairs),
        np.zeros(3),
    )
    a1 /= np.linalg.norm(a1)

    base_atoms = [atom for atom in residue if "P" not in atom.get_name() and "'" not in atom.get_name()]
    toward_backbone = residue["O4'"].get_coord() - np.mean([atom.get_coord() for atom in base_atoms], axis=0)
    a3 = np.zeros(3)
    for first, second, third in permutations(range(len(ring_names)), 3):
        v1 = ring[first] - ring[second]
        v2 = ring[first] - ring[third]
        v1 /= np.linalg.norm(v1)
        v2 /= np.linalg.norm(v2)
        normal = np.cross(v1, v2)
        normal /= np.linalg.norm(normal)
        if normal @ toward_backbone < 0:
            normal = -normal
        a3 += normal
    a3 /= np.linalg.norm(a3)
    a3 -= a3 @ a1 * a1
    a3 /= np.linalg.norm(a3)
    return a1, a3


def test_conversion_maps_overlap_rows_and_writes_normalized_oxdna_frames(tmp_path):
    strands_a = [strand("a_long", "AAAACCCC"), strand("a_short", "GGGG")]
    strands_b = [strand("b_long", "TTTTGGGG"), strand("b_short", "CCCC")]
    structure, rows = prepare_fusion_structure(strands_a, strands_b)

    topology, configuration, pairs, box = convert_structure_to_oxdna(structure, rows)

    assert len(topology["base"]) == sum(len(chain) for chain in structure[0])
    assert len(configuration) == len(topology["base"])
    assert min(topology["strand"]) == 1
    assert ["".join(topology["base"][ids]) for ids in topology["strands"].values()] == [
        "AAAACCCC", "GGGG", "TTTTGGGG", "CCCC",
    ]
    assert len(pairs) == 4
    assert len(set(map(tuple, pairs))) == len(pairs)
    assert all(0 <= i < len(configuration) and 0 <= j < len(configuration) for i, j in pairs)
    assert all(isclose(np.linalg.norm(row[3:6]), 1.0, abs_tol=1e-10) for row in configuration)
    assert all(isclose(np.linalg.norm(row[6:9]), 1.0, abs_tol=1e-10) for row in configuration)
    assert all(isclose(float(np.dot(row[3:6], row[6:9])), 0.0, abs_tol=0.1)
               for row in configuration)
    assert box >= max(np.ptp(configuration[:, axis]) for axis in range(3)) + 20.0
    first_chain = next(structure[0].get_chains())
    sugar_tangent = first_chain[2]["C1'"].get_coord() - first_chain[1]["C1'"].get_coord()
    assert float(np.dot(configuration[0, 6:9], sugar_tangent)) < 0.0
    backbone = backbone_sites(configuration)
    bonded_lengths = [
        np.linalg.norm(backbone[index] - backbone[neighbor])
        for index, neighbor in enumerate(topology["n3"])
        if neighbor >= 0
    ]
    assert bonded_lengths
    assert all(0.5 <= length <= 1.0 for length in bonded_lengths)
    hydrogen_bond_sites = configuration[:, :3] + 0.4 * configuration[:, 3:6]
    a, b, c, d = topology["strands"].values()
    assert pairs == list(zip(a[:4], reversed(c[:4])))
    for left, right in pairs + list(zip(a[4:], reversed(b))) + list(zip(c[4:], reversed(d))):
        separation = hydrogen_bond_sites[right] - hydrogen_bond_sites[left]
        distance = np.linalg.norm(separation)
        assert 0.25 <= distance <= 1.8

    seq_dep_path = copy_bundled_sequence_parameters(tmp_path / "sequence.dat")
    prepare_fusion_md_inputs(
        tmp_path, topology, configuration, pairs, box,
        {
            "name": "test-fusion",
            "salt_M": 0.5,
            "md_backend": "CPU",
            "temperature_C": 25.0,
            "fusion_steps": 1000,
            "trap_stiffness": 1.0,
            "trap_r0": 0.5,
            "print_conf_interval": 100,
        },
        seq_dep_path,
        decomposition_context={
            "partner_a_strands": [1, 2],
            "partner_b_strands": [3, 4],
            "sticky_length_a": len({left for left, _ in pairs}),
            "sticky_length_b": len({right for _, right in pairs}),
            "duplex_a_ids": sorted({left for left, _ in pairs}),
            "duplex_b_ids": sorted({right for _, right in pairs}),
        },
    )

    trap_text = (tmp_path / "mutual_trap.txt").read_text()
    assert trap_text.count("type = mutual_trap") == 2 * len(pairs)
    assert "type = mutual_trap" in trap_text
    assert (tmp_path / "input").is_file()
    assert f"{SEQ_DEP_KEY} = sequence.dat" in (tmp_path / "input").read_text()
    assert "seq_dep_key =" not in (tmp_path / "input").read_text()
    assert (tmp_path / "sticky_pairs.op").is_file()
    assert (tmp_path / "topology.top").is_file()
    assert (tmp_path / "start.dat").is_file()
    input_text = (tmp_path / "input").read_text()
    assert "name = energy_split.dat" in input_text
    assert "name = energy_split.dat\n\tprint_every = 100\n" in input_text
    prepare = json.loads((tmp_path / "prepare.json").read_text())
    assert prepare["partner_a_strands"] == [1, 2]
    assert prepare["partner_b_strands"] == [3, 4]
    assert prepare["duplex_a_ids"] == sorted({left for left, _ in pairs})


def test_conversion_preserves_two_cg_junction_and_original_duplex_geometry():
    strands_a = [strand("a_long", "CGTATATA"), strand("a_short", "TATATA")]
    strands_b = [strand("b_long", "CGTATATA"), strand("b_short", "TATATA")]
    structure, rows = prepare_fusion_structure(strands_a, strands_b)

    topology, configuration, pairs, _ = convert_structure_to_oxdna(structure, rows)

    assert pairs == [(0, 15), (1, 14)]
    assert [(topology["base"][left], topology["base"][right]) for left, right in pairs] == [
        ("C", "G"), ("G", "C"),
    ]

    a, b, c, d = topology["strands"].values()
    original_duplex_pairs = list(zip(a[2:], reversed(b))) + list(zip(c[2:], reversed(d)))
    assert len(original_duplex_pairs) == 12
    backbone = backbone_sites(configuration)
    for left, right in pairs:
        separation = configuration[right, :3] + 0.4 * configuration[right, 3:6]
        separation -= configuration[left, :3] + 0.4 * configuration[left, 3:6]
        distance = np.linalg.norm(separation)
        assert 0.25 <= distance <= 1.8
        axis = separation / distance
        assert configuration[left, 3:6] @ axis > 0.75
        assert configuration[right, 3:6] @ axis < -0.75
        assert configuration[left, 6:9] @ configuration[right, 6:9] < -0.85

    for left, right in original_duplex_pairs:
        separation = configuration[right, :3] + 0.4 * configuration[right, 3:6]
        separation -= configuration[left, :3] + 0.4 * configuration[left, 3:6]
        distance = np.linalg.norm(separation)
        assert 0.25 <= distance <= 1.0
        axis = separation / distance
        assert configuration[left, 3:6] @ axis > 0.85
        assert configuration[right, 3:6] @ axis < -0.85
        assert configuration[left, 6:9] @ configuration[right, 6:9] < -0.85
    bonded_lengths = [
        np.linalg.norm(backbone[index] - backbone[neighbor])
        for index, neighbor in enumerate(topology["n3"])
        if neighbor >= 0
    ]
    assert all(0.5 <= length <= 1.0 for length in bonded_lengths)


def test_archived_conversion_preserves_all_original_duplex_pairs_at_step_zero():
    metadata, structure = archived_fusion_case()

    topology, configuration, pairs, _ = convert_structure_to_oxdna(
        structure, metadata["junction_rows"],
    )

    strands = list(topology["strands"].values())
    original_pairs = list(zip(strands[0], reversed(strands[1][:6])))
    original_pairs += list(zip(strands[2][:6], reversed(strands[3])))
    assert len(original_pairs) == 12
    assert pairs == [(12, 21), (13, 20)]
    complementary = {"A": "T", "T": "A", "C": "G", "G": "C"}
    assert all(
        complementary[topology["base"][left]] == topology["base"][right]
        for left, right in original_pairs
    )

    hydrogen_bond_sites = configuration[:, :3] + 0.4 * configuration[:, 3:6]
    unpaired_distances = [
        np.linalg.norm(hydrogen_bond_sites[right] - hydrogen_bond_sites[left])
        for left in range(14)
        for right in range(14, 28)
        if (left, right) not in pairs and (right, left) not in pairs
    ]
    assert min(unpaired_distances) >= 0.5 - 1e-6
    for left, right in original_pairs:
        separation = hydrogen_bond_sites[right] - hydrogen_bond_sites[left]
        distance = np.linalg.norm(separation)
        axis = separation / distance
        assert distance < 0.75
        assert configuration[left, 3:6] @ axis > 0.85
        assert configuration[right, 3:6] @ axis < -0.85
        assert configuration[left, 6:9] @ configuration[right, 6:9] < -0.95


def test_archived_conversion_internal_distances_match_tacoxdna_xyz(tmp_path):
    metadata, structure = archived_fusion_case()
    topology, configuration, _, _ = convert_structure_to_oxdna(
        structure, metadata["junction_rows"],
    )
    generator = (
        Path(__file__).parents[1] / "src" / "taxcoxDNA" / "util" / "tacoxDNA"
        / "src" / "XYZ_oxDNA.py"
    )
    centerline = tmp_path / "centerline.dat"
    centerline.write_text("".join(
        f"0 0 {position * 0.3897628551303122:.12f}\n" for position in range(8)
    ))
    sequence = tmp_path / "sequence.dat"
    sequence.write_text("AAAAAAAA\n")
    subprocess.run(
        [
            sys.executable, "-B", str(generator), str(centerline), "--open", "--dsDNA",
            "--seed", "0", "--sequence", str(sequence),
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    reference = np.loadtxt(tmp_path / "centerline.dat.oxdna", skiprows=3)
    strands = list(topology["strands"].values())
    actual_by_strand = [
        configuration[strands[0]],
        configuration[strands[1][:6]],
        configuration[strands[2][:6]],
        configuration[strands[3]],
    ]
    reference_by_strand = [
        reference[[13, 12, 11, 10, 9, 8]],
        reference[[7, 6, 5, 4, 3, 2]],
        reference[[7, 6, 5, 4, 3, 2]],
        reference[[13, 12, 11, 10, 9, 8]],
    ]

    for actual, expected in zip(actual_by_strand, reference_by_strand):
        for actual_sites, expected_sites in (
            (actual[:, :3], expected[:, :3]),
            (actual[:, :3] + 0.4 * actual[:, 3:6], expected[:, :3] + 0.4 * expected[:, 3:6]),
            (actual[:, :3] - 0.4 * actual[:, 3:6], expected[:, :3] - 0.4 * expected[:, 3:6]),
        ):
            actual_distances = np.linalg.norm(actual_sites[:, None] - actual_sites[None, :], axis=2)
            expected_distances = np.linalg.norm(
                expected_sites[:, None] - expected_sites[None, :], axis=2,
            )
            np.testing.assert_allclose(actual_distances, expected_distances, atol=1e-6)


@pytest.mark.skipif(not oxdna_container_available(), reason="oxDNA Docker image is required for archived MD regression")
def test_archived_case_trap_free_md_then_junction_traps(tmp_path):
    metadata, structure = archived_fusion_case()
    topology, configuration, pairs, box = convert_structure_to_oxdna(
        structure, metadata["junction_rows"],
    )
    strands = list(topology["strands"].values())
    original_pairs = list(zip(strands[0], reversed(strands[1][:6])))
    original_pairs += list(zip(strands[2][:6], reversed(strands[3])))
    simulation = metadata["simulation"]
    settings = {
        "name": metadata["run_id"],
        "salt_M": simulation["salt_M"],
        "md_backend": "CPU",
        "temperature_C": simulation["temperature_C"],
        "fusion_steps": simulation["steps"],
        "trap_stiffness": simulation["trap_stiffness"],
        "trap_r0": simulation["trap_r0"],
        "print_conf_interval": 100,
    }

    observed_junction_pairs = set()
    for mode in ("trap_free", "junction_traps"):
        run_folder = tmp_path / mode
        run_folder.mkdir()
        seq_dep_path = copy_bundled_sequence_parameters(run_folder / "sequence.dat")
        prepare_fusion_md_inputs(
            run_folder, topology, configuration, pairs, box, settings, seq_dep_path,
        )
        input_path = run_folder / "input"
        input_text = input_path.read_text() + f"\nseed = {simulation['seed']}\n"
        assert f"dt = {simulation['dt']}" in input_text
        if mode == "trap_free":
            input_text = input_text.replace("external_forces = true", "external_forces = false")
        input_path.write_text(input_text)

        trap_text = (run_folder / "mutual_trap.txt").read_text()
        trap_pairs = []
        lines = trap_text.splitlines()
        for index, line in enumerate(lines):
            if line.startswith("particle = "):
                trap_pairs.append((int(line.split("=", 1)[1]), int(lines[index + 1].split("=", 1)[1])))
        assert trap_pairs == [(12, 21), (21, 12), (13, 20), (20, 13)]
        assert "pair1 = 12, 21" in (run_folder / "sticky_pairs.op").read_text()
        assert "pair2 = 13, 20" in (run_folder / "sticky_pairs.op").read_text()

        if mode == "trap_free":
            write_pair_energy_analysis(
                run_folder, "start.dat", "start_pair_energies.dat",
                simulation["temperature_C"], simulation["salt_M"],
            )
            run_oxdna_container(run_folder, "DNAnalysis", "input_analysis")
            initial_energies, initial_steps = parse_pair_energy_file(
                run_folder / "start_pair_energies.dat",
            )
            assert initial_steps.tolist() == [0]
            initial = initial_energies[initial_energies["frame"] == 0]
            for left, right in original_pairs:
                pair = initial[
                    ((initial["i"] == left) & (initial["j"] == right))
                    | ((initial["i"] == right) & (initial["j"] == left))
                ]
                assert len(pair) == 1, f"original duplex pair {left}-{right} missing at step zero"
                assert pair.iloc[0]["HB"] < 0, (
                    f"original duplex pair {left}-{right} has no step-zero HB energy"
                )

        run_oxdna_container(run_folder, "oxDNA", "input")
        assert (run_folder / "last_conf.dat").is_file()
        assert (run_folder / "trajectory.dat").is_file()
        assert (
            f"t = {simulation['steps']}"
            in (run_folder / "last_conf.dat").read_text().splitlines()[0]
        )
        if mode == "trap_free":
            write_pair_energy_analysis(
                run_folder, "trajectory.dat", "trap_free_pair_energies.dat",
                simulation["temperature_C"], simulation["salt_M"],
            )
            run_oxdna_container(run_folder, "DNAnalysis", "input_analysis")
            trap_free_energies, trap_free_steps = parse_pair_energy_file(
                run_folder / "trap_free_pair_energies.dat",
            )
            assert len(trap_free_steps) and trap_free_steps[-1] == simulation["steps"]
            final_frame = trap_free_energies["frame"].max()
            final_energies = trap_free_energies[
                trap_free_energies["frame"] == final_frame
            ]
            retained_pairs = []
            for left, right in original_pairs:
                pair = final_energies[
                    ((final_energies["i"] == left) & (final_energies["j"] == right))
                    | ((final_energies["i"] == right) & (final_energies["j"] == left))
                ]
                if len(pair) == 1 and pair.iloc[0]["HB"] < 0:
                    retained_pairs.append((left, right))
            print("Trap-free original pairs with negative final HB energy:", retained_pairs)
            retained_pair_set = set(retained_pairs)
            retained_by_duplex = [
                sum(pair in retained_pair_set for pair in duplex_pairs)
                for duplex_pairs in (original_pairs[:6], original_pairs[6:])
            ]
            assert all(count >= 4 for count in retained_by_duplex), (
                f"trap-free MD retained too few original pairs per duplex: {retained_by_duplex}"
            )
        if mode == "junction_traps":
            write_pair_energy_analysis(
                run_folder, "trajectory.dat", "all_pair_energies.dat",
                simulation["temperature_C"], simulation["salt_M"],
            )
            run_oxdna_container(run_folder, "DNAnalysis", "input_analysis")
            pair_energies, steps = parse_pair_energy_file(run_folder / "all_pair_energies.dat")
            assert len(steps) and steps[-1] == simulation["steps"]
            for left, right in pairs:
                selected = pair_energies[
                    ((pair_energies["i"] == left) & (pair_energies["j"] == right))
                    | ((pair_energies["i"] == right) & (pair_energies["j"] == left))
                ]
                if (selected["HB"] < 0).any():
                    observed_junction_pairs.add((left, right))

    print(f"Observed trapped junction pairs with negative HB energy: {sorted(observed_junction_pairs)}")


def test_fusion_score_uses_only_bundled_sequence_parameters(tmp_path):
    assert "seq_dep_file" not in OxdnaFusionScoreSettings.model_fields
    assert "seq_dep_key" not in OxdnaFusionScoreSettings.model_fields
    assert "seq_dep_file" in OxdnaFusionScoreSystem.model_fields

    source = Path(__file__).parents[1] / "src" / "oxdna" / "data" / OXDNA2_SEQUENCE_PARAMETERS
    destination = copy_bundled_sequence_parameters(tmp_path / OXDNA2_SEQUENCE_PARAMETERS)
    assert destination.read_bytes() == source.read_bytes()
    assert b"STCK_FACT_EPS" in destination.read_bytes()


def test_conversion_rejects_missing_or_invalid_overlap_rows():
    aligned = align_dna_strands([strand("a", "ACGT"), strand("b", "ACGT")])
    structure = build_dna_structure(aligned)

    with pytest.raises(ValueError, match="no complementary overlap"):
        convert_structure_to_oxdna(structure, [])

    invalid_row = alignment_rows(aligned)[0] | {"strand_a_position": 100}
    with pytest.raises(ValueError, match="position"):
        convert_structure_to_oxdna(structure, [invalid_row])


def test_sequence_fusion_preparation_preserves_partner_strand_groups():
    runner = SimpleNamespace(files=[])
    structure, _, partner_a, partner_b = _prepare_fusion_outputs(
        [strand("a_long", "AAAACCCC"), strand("a_short", "GGGG")],
        [strand("b_long", "TTTTGGGG"), strand("b_short", "CCCC")],
        runner,
    )

    chain_count = len(list(structure[0].get_chains()))
    assert partner_a == [1, 2]
    assert partner_b == [3, 4]
    assert len(partner_a) + len(partner_b) == chain_count


def test_conversion_rejects_implausible_bonded_geometry():
    strands_a = [strand("a_long", "AAAACCCC"), strand("a_short", "GGGG")]
    strands_b = [strand("b_long", "TTTTGGGG"), strand("b_short", "CCCC")]
    structure, rows = prepare_fusion_structure(strands_a, strands_b)
    residue = structure[0]["A"][2]
    residue["P"].set_coord(residue["P"].get_coord() + np.array([20.0, 0.0, 0.0]))

    with pytest.raises(ValueError, match="backbone bond"):
        convert_structure_to_oxdna(structure, rows)


def test_conversion_rejects_degenerate_anchor_frames():
    strands_a = [strand("a_long", "AAAACCCC"), strand("a_short", "GGGG")]
    strands_b = [strand("b_long", "TTTTGGGG"), strand("b_short", "CCCC")]
    structure, rows = prepare_fusion_structure(strands_a, strands_b)
    residue = structure[0]["A"][1]
    for name in ("C2", "C4", "C5", "C6", "N1", "N3"):
        residue[name].set_coord(residue["C1'"].get_coord())

    with pytest.raises(ValueError, match="degenerate DNA anchor geometry"):
        convert_structure_to_oxdna(structure, rows)


def test_conversion_rejects_missing_base_frame_atoms():
    strands_a = [strand("a_long", "AAAACCCC"), strand("a_short", "GGGG")]
    strands_b = [strand("b_long", "TTTTGGGG"), strand("b_short", "CCCC")]
    structure, rows = prepare_fusion_structure(strands_a, strands_b)
    structure[0]["A"][1].detach_child("C6")

    with pytest.raises(ValueError, match="missing base-frame atoms C6"):
        convert_structure_to_oxdna(structure, rows)


def test_conversion_orients_frames_from_base_plane_with_sparse_sugar_anchors():
    strands_a = [strand("a_long", "AAAACCCC"), strand("a_short", "GGGG")]
    strands_b = [strand("b_long", "TTTTGGGG"), strand("b_short", "CCCC")]
    structure, rows = prepare_fusion_structure(strands_a, strands_b)
    chain = structure[0]["B"]
    chain.detach_child(chain[4].id)
    first, second = chain[1], chain[2]
    sugar = first["C1'"].get_coord()
    a1 = first["N1"].get_coord() - sugar
    a1 /= np.linalg.norm(a1)
    second["C1'"].set_coord(sugar + a1 * 3.0)
    _, expected_a3 = tacoxdna_axes(first)

    _, configuration, _, _ = convert_structure_to_oxdna(structure, rows)

    np.testing.assert_allclose(configuration[len(structure[0]["A"]), 6:9], expected_a3, atol=1e-8)


def test_conversion_keeps_bond_lengths_in_range_after_local_correction():
    strands_a = [strand("a_long", "AAAACCCC"), strand("a_short", "GGGG")]
    strands_b = [strand("b_long", "TTTTGGGG"), strand("b_short", "CCCC")]
    structure, rows = prepare_fusion_structure(strands_a, strands_b)
    topology, initial, _, _ = convert_structure_to_oxdna(structure, rows)
    initial_backbone = backbone_sites(initial)
    particle = 2
    direction = initial_backbone[particle] - initial_backbone[particle + 1]
    direction /= np.linalg.norm(direction)
    residue = structure[0]["A"][particle + 1]
    displacement = direction * 1.0
    for atom in residue:
        atom.set_coord(atom.get_coord() + displacement)
    if "virtual_P" in residue.xtra:
        residue.xtra["virtual_P"] += displacement

    topology, configuration, _, _ = convert_structure_to_oxdna(structure, rows)
    backbone = backbone_sites(configuration)
    lengths = [
        np.linalg.norm(backbone[index] - backbone[neighbor])
        for index, neighbor in enumerate(topology["n3"])
        if neighbor >= 0
    ]
    assert np.all((np.asarray(lengths) >= 0.5) & (np.asarray(lengths) <= 1.0))


def test_conversion_rejects_implausible_hydrogen_bond_site_separation():
    strands_a = [strand("a_long", "AAAACCCC"), strand("a_short", "GGGG")]
    strands_b = [strand("b_long", "TTTTGGGG"), strand("b_short", "CCCC")]
    structure, rows = prepare_fusion_structure(strands_a, strands_b)
    chain = structure[0][rows[0]["strand_b_chain"]]
    offset = np.array([-100.0, 0.0, 0.0])
    for residue in chain:
        for atom in residue:
            atom.set_coord(atom.get_coord() + offset)
        if "virtual_P" in residue.xtra:
            residue.xtra["virtual_P"] += offset

    with pytest.raises(ValueError, match="hydrogen-bond site separation"):
        convert_structure_to_oxdna(structure, rows)


def test_pair_energy_sums_select_overlap_and_include_zero_interaction_frames():
    columns = ["i", "j", *TERMS, "total", "frame"]
    records = []
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    records.append([0, 3, *values, sum(values), 0])
    records.append([1, 2, *([100.0] * len(TERMS)), 800.0, 0])
    records.append([3, 0, *([2.0] * len(TERMS)), 16.0, 2])
    pair_frame = pd.DataFrame(records, columns=columns)

    rows = sum_overlap_pair_energies(pair_frame, [10, 20, 30], [(0, 3)])

    assert [row["step"] for row in rows] == [10, 20, 30]
    assert isclose(rows[0]["E_overlap"], sum(values))
    assert rows[1]["E_overlap"] == 0.0
    assert all(rows[1][term] == 0.0 for term in TERMS)
    assert rows[2]["E_overlap"] == 16.0
    assert all(rows[2][term] == 2.0 for term in TERMS)


def test_parser_preserves_frames_without_interacting_pairs(tmp_path):
    path = tmp_path / "all_pair_energies.dat"
    path.write_text("#id1 id2 time = 10\n#id1 id2 time = 20\n")
    data, steps = parse_pair_energy_file(path)
    assert list(steps) == [10, 20]
    rows = sum_overlap_pair_energies(data, steps, [(0, 1)])
    assert [row["E_overlap"] for row in rows] == [0.0, 0.0]


@pytest.mark.asyncio
async def test_fusion_score_output_decomposes_archived_pair_energies(tmp_path, monkeypatch):
    module = import_module("oxdna.nodes.oxdna_fusion_score")
    save = AsyncMock(side_effect=lambda model: model.model_dump_doc())
    monkeypatch.setattr(module, "context", SimpleNamespace(db=SimpleNamespace(save=save)))
    monkeypatch.setattr(
        module.FileStack,
        "get",
        lambda file_stack, local_dir=None: file_stack.get_raw(None, local_dir),
    )

    topology, initial, pairs, box = convert_structure_to_oxdna(*prepare_fusion_structure(
        [strand("a_long", "AAAACCCC"), strand("a_short", "GGGG")],
        [strand("b_long", "TTTTGGGG"), strand("b_short", "CCCC")],
    ))
    run = tmp_path / "fusion"
    run.mkdir()
    write_topology(topology, run / "topology.top")
    write_configuration(run / "start.dat", initial, box)
    write_configuration(run / "last_conf.dat", initial, box, t=1000)
    pd.DataFrame([{"step": 0, "E_overlap": -1.5}]).to_csv(
        run / "fusion_overlap_energy_per_frame.csv", index=False
    )

    partner_a = [particle for particle, partner in enumerate(topology["strand"]) if partner in (1, 2)]
    partner_b = [particle for particle, partner in enumerate(topology["strand"]) if partner in (3, 4)]
    duplex_a = sorted({left for left, _ in pairs})
    duplex_b = sorted({right for _, right in pairs})
    other_a = [particle for particle in partner_a if particle not in duplex_a]
    other_b = [particle for particle in partner_b if particle not in duplex_b]
    nick_a, nick_b = other_a[0], other_b[1]
    selected_pairs = [
        (pairs[0][0], pairs[0][1], -1.0),
        (nick_a, other_b[2], -2.0),
        (other_a[2], nick_b, -3.0),
        (other_a[3], other_b[3], -4.0),
        (partner_a[0], partner_a[1], -100.0),
    ]
    prepare = {
        "partner_a_strands": [1, 2],
        "partner_b_strands": [3, 4],
        "duplex_a_ids": duplex_a,
        "duplex_b_ids": duplex_b,
        "duplex_a_3end": nick_a,
        "duplex_b_3end": nick_b,
    }
    (run / "prepare.json").write_text(json.dumps(prepare))

    lines = ["#id1 id2 time = 10\n"]
    for left, right, energy in selected_pairs:
        terms = [0.0] * len(TERMS)
        terms[TERMS.index("DH")] = energy
        lines.append(f"{left} {right} " + " ".join(map(str, terms)) + f" {energy}\n")
    lines.append("#id1 id2 time = 20\n")
    (run / "all_pair_energies.dat").write_text("".join(lines))
    split_terms = [0.0] * len(TERMS)
    split_terms[TERMS.index("DH")] = sum(energy for _, _, energy in selected_pairs) / len(topology["strand"])
    (run / "energy_split.dat").write_text(
        "10 " + " ".join(map(str, split_terms)) + "\n"
    )
    for filename in ("dnanalysis.log", "input_analysis", "sticky_bonds.dat", "sticky_pairs.op"):
        (run / filename).write_text(f"diagnostic: {filename}\n")

    archive = pack_directory(run)
    placeholder = tmp_path / "placeholder.dat"
    placeholder.write_text("placeholder\n")
    file_stack = module.FileStack.from_local_file(placeholder, in_memory=True)
    md = OxdnaConfigurationResult(
        system_name="test", step="1000", qc_status="ok", problems=[], warnings=[],
        oxdna_version="test", seq_dep_sha256="test", folder=file_stack, configuration=file_stack,
    )
    score = OxdnaFusionScoreResult(
        system_name="test", md=md, summary=SimpleTable(name="summary"), folder=archive,
    )
    runner = NodeRunner(name="fusion_score_output", task_id=ObjectId())
    monkeypatch.chdir(tmp_path)

    await module._present_fusion_score_output(score, runner)

    folder = tmp_path / "fusion_score_output" / "unpacked" / "tree" / "fusion"
    decomposed = pd.read_csv(folder / "fusion_bond_energy_per_frame.csv")
    assert decomposed["step"].tolist() == [10, 20]
    assert decomposed.loc[0, "E_bind"] == -10.0
    assert decomposed.loc[0, "E_bind duplex"] == -1.0
    assert decomposed.loc[0, "E_bind nick A"] == -2.0
    assert decomposed.loc[0, "E_bind nick B"] == -3.0
    assert decomposed.loc[0, "E_bind other"] == -4.0
    assert decomposed.loc[1, "E_bind"] == 0.0
    qc = json.loads((folder / "fusion_decomposition_qc.json").read_text())
    assert qc["frames"] == 2
    assert qc["frames_compared"] == 1
    assert qc["max_deviation_from_energy_split"] == pytest.approx(0.0)
    assert qc["status"] == "warn"
    assert "no same-step samples for 1 pair-energy frames" in qc["warnings"][0]
    assert {file.name for file in runner.files} >= {
        "fusion_md_final.pdb",
        "fusion_bond_energy.csv",
        "fusion_bond_energy_per_frame.csv",
        "fusion_decomposition_qc.json",
    }
    tables = [call.args[0] for call in save.await_args_list if isinstance(call.args[0], TableArtifactModel)]
    assert len(tables) == 3
    assert any([column.field for column in table.columns_defs] == ["quantity", "mean", "sem", "tau_frames"]
               for table in tables)