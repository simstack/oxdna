import shutil
import subprocess
import sys
from importlib import import_module
from inspect import Parameter, signature
from pathlib import Path
from types import SimpleNamespace
import pytest
from odmantic import Model
from simstack.core.definitions import TaskStatus
from simstack.core.node_runner import NodeRunner
from simstack.models import FileStack
from oxdna.models.biopython_records import ChainRecord, ModelRecord, ResidueRecord, StructureRecord

import taxcoxDNA
from taxcoxDNA.models.converters import (
    CadnanoToOxdnaInput,
    LammpsToOxdnaInput,
    OxdnaToPdbInput,
    TacoConversionResult,
    TiamatToOxdnaInput,
    XYZToOxdnaInput,
)
from taxcoxDNA.nodes import converters
from taxcoxDNA.util import conversion


NODE_NAMES = [
    "xyz_to_oxdna",
    "oxdna_to_lammps",
    "lammps_to_oxdna",
    "oxdna_to_pdb",
    "pdb_to_oxdna",
    "cadnano_to_oxdna",
    "cando_to_oxdna",
    "tiamat_to_oxdna",
    "vhelix_to_oxdna",
    "rpoly_to_oxdna",
    "scadnano_to_oxdna",
]

UPSTREAM_TESTS = Path(__file__).parents[1] / "src" / "taxcoxDNA" / "util" / "tacoxDNA" / "tests"


class Runner:
    def __init__(self):
        self.errors = []
        self.infos = []

    def error(self, message):
        self.errors.append(message)

    def info(self, message):
        self.infos.append(message)

    def fail(self, msg):
        return msg


class MemoryDB:
    def __init__(self):
        self.saved = []

    async def save(self, value):
        self.saved.append(value)
        return value


def _init_test_db(monkeypatch):
    db = MemoryDB()
    monkeypatch.setattr(conversion, "context", SimpleNamespace(db=db))
    monkeypatch.setattr(
        FileStack,
        "get",
        lambda stack, local_dir=None: stack.get_raw("self", local_dir),
    )
    return db


def test_all_nodes_are_decorated_model_inputs_and_exported():
    for name in NODE_NAMES:
        module = import_module("taxcoxDNA.nodes.converters")
        node_function = getattr(module, name)
        assert getattr(taxcoxDNA, name) is node_function
        assert getattr(converters, name) is node_function
        assert node_function.__wrapped__.__module__ == module.__name__
        parameters = list(signature(node_function).parameters.values())
        assert parameters[-1].kind is Parameter.VAR_KEYWORD
        for parameter in parameters[:-1]:
            assert isinstance(parameter.annotation, type)
            assert issubclass(parameter.annotation, Model)


def test_converter_input_imports_in_clean_process():
    script = (
        "import sys; "
        "from taxcoxDNA.models.converters import OxdnaToPdbInput; "
        "import oxdna; "
        "assert 'oxdna.nodes.workflow' not in sys.modules; "
        "assert set(oxdna.__all__).issubset(dir(oxdna)); "
        "assert oxdna.oxdna_fusion_score is "
        "__import__('oxdna.nodes.workflow', fromlist=['oxdna_fusion_score']).oxdna_fusion_score; "
        "from taxcoxDNA.nodes import oxdna_to_pdb as node_export; "
        "from taxcoxDNA.nodes.converters import oxdna_to_pdb as converter_node; "
        "from taxcoxDNA import oxdna_to_pdb as package_export; "
        "assert node_export is converter_node is package_export"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_optional_uploads_are_validated_and_hidden_until_enabled():
    file_stack = FileStack.from_string("sequence", "sequence.dat")
    defaults = XYZToOxdnaInput(centerline=file_stack)
    assert defaults.use_sequence is False
    assert defaults.sequence is None

    with_sequence = XYZToOxdnaInput(centerline=file_stack, sequence=file_stack)
    assert with_sequence.use_sequence is True
    assert with_sequence.sequence is file_stack

    with pytest.raises(ValueError, match="required when use_sequence is enabled"):
        XYZToOxdnaInput(centerline=file_stack, use_sequence=True)
    with pytest.raises(ValueError, match="only valid for double-stranded"):
        XYZToOxdnaInput(centerline=file_stack, double_stranded=False, nicked=True)

    ui = XYZToOxdnaInput.ui_schema()
    assert ui["use_sequence"]["ui:widget"] == "checkbox"
    assert ui["sequence"]["ui:condition"] == {"use_sequence": True}
    assert "sequence" not in XYZToOxdnaInput.json_schema()["properties"]

    trajectory = LammpsToOxdnaInput(data_file=file_stack)
    assert trajectory.use_trajectory is False
    assert trajectory.trajectory is None
    assert OxdnaToPdbInput(topology=file_stack, configuration=file_stack).use_rmsf_file is False
    assert CadnanoToOxdnaInput(design=file_stack, lattice="sq").use_sequence is False


def test_tiamat_default_base_accepts_documented_values():
    input_file = FileStack.from_string("{}", "design.json")
    assert TiamatToOxdnaInput(tiamat=input_file, default_base="g").default_base == "G"
    assert TiamatToOxdnaInput(tiamat=input_file, default_base="17").default_base == 17
    with pytest.raises(ValueError, match="default_base must be"):
        TiamatToOxdnaInput(tiamat=input_file, default_base="invalid")


def test_argument_builders_map_options_to_upstream_cli():
    assert converters.build_rpoly_to_oxdna_arguments(
        SimpleNamespace(seed=None, print_oxview=True), {"rpoly": Path("design.rpoly")}
    ) == ["design.rpoly", "-o"]
    centerline = Path("centerline.dat")
    sequence = Path("sequence.dat")
    xyz = XYZToOxdnaInput(
        centerline=FileStack.from_string("0 0 0", "centerline.dat"),
        closed=False,
        double_stranded=False,
        supercoiling_density=0.1,
        writhe=2.0,
        seed=42,
        use_sequence=True,
        sequence=FileStack.from_string("ACGT", "sequence.dat"),
    )
    assert converters.build_xyz_arguments(xyz, {"centerline": centerline, "sequence": sequence}) == [
        "centerline.dat", "--open", "--ssDNA", "--supercoiling", "0.1", "--writhe", "2.0",
        "--seed", "42", "--sequence", "sequence.dat",
    ]

    pdb = OxdnaToPdbInput(
        topology=FileStack.from_string("top", "input.top"),
        configuration=FileStack.from_string("conf", "input.oxdna"),
        direction="35",
        hydrogens=False,
        uniform_residue_names=True,
        one_file_per_strand=True,
        use_rmsf_file=True,
        rmsf_file=FileStack.from_string("[]", "rmsf.json"),
    )
    assert converters.build_oxdna_to_pdb_arguments(
        pdb,
        {"topology": Path("input.top"), "configuration": Path("input.oxdna"), "rmsf_file": Path("rmsf.json")},
    ) == [
        "input.top", "input.oxdna", "35", "--hydrogens", "false", "--uniform-residue-names",
        "--one-file-per-strand", "--rmsf-file", "rmsf.json",
    ]


@pytest.mark.asyncio
async def test_run_conversion_stages_inputs_isolates_execution_and_saves_all_outputs(monkeypatch, tmp_path):
    upstream = tmp_path / "upstream"
    (upstream / "src").mkdir(parents=True)
    script = upstream / "src" / "fake.py"
    script.write_text(
        "import pathlib, sys\n"
        "source = pathlib.Path(sys.argv[1])\n"
        "assert source.parent == pathlib.Path.cwd()\n"
        "source.with_name(source.name + '.result').write_text(source.read_text())\n"
    )
    monkeypatch.setattr(conversion, "TACOXDNA_ROOT", upstream)
    db = _init_test_db(monkeypatch)
    source = tmp_path / "user data.txt"
    source.write_text("source payload")
    runner = Runner()

    result = await conversion.run_conversion(
        converter="fake",
        script_name="fake.py",
        file_inputs={"input": (FileStack.from_local_file(source), "input.txt")},
        build_arguments=lambda paths: [str(paths["input"])],
        required_outputs=lambda paths, _work: [Path(str(paths["input"]) + ".result")],
        node_runner=runner,
    )

    assert result.converter == "fake"
    collected = list(result.files)
    assert [file.name for file in collected] == ["input_user data.txt.result"]
    assert len(db.saved) == 2
    assert runner.errors == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("script_content", "message"),
    [
        ("raise SystemExit(7)\n", "conversion failed: 7"),
        ("pass\n", "did not produce a non-empty output file"),
    ],
)
async def test_run_conversion_reports_process_and_output_failures(monkeypatch, tmp_path, script_content, message):
    upstream = tmp_path / "upstream"
    (upstream / "src").mkdir(parents=True)
    (upstream / "src" / "fake.py").write_text(script_content)
    monkeypatch.setattr(conversion, "TACOXDNA_ROOT", upstream)
    _init_test_db(monkeypatch)
    source = tmp_path / "source.txt"
    source.write_text("input")
    runner = Runner()

    result = await conversion.run_conversion(
        converter="fake",
        script_name="fake.py",
        file_inputs={"input": (FileStack.from_local_file(source), "input.txt")},
        build_arguments=lambda paths: [str(paths["input"])],
        required_outputs=lambda paths, _work: [Path(str(paths["input"]) + ".result")],
        node_runner=runner,
    )

    assert message in result
    assert runner.errors and message in runner.errors[0]


def _pdb_atom(chain_id, serial_number, residue_number):
    return (
        f"ATOM  {serial_number:5d}  P   DA {chain_id}{residue_number:4d}    "
        f"{serial_number * 2.0:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{20.0:6.2f}          P \n"
        "END\n"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("one_file_per_strand", [False, True])
async def test_oxdna_to_pdb_persists_structure_preview_and_keeps_downloads(
    monkeypatch, tmp_path, one_file_per_strand
):
    upstream = tmp_path / "upstream"
    (upstream / "src").mkdir(parents=True)
    (upstream / "src" / "oxDNA_PDB.py").write_text(
        "import pathlib, sys\n"
        "configuration = pathlib.Path(sys.argv[2])\n"
        f"single = {_pdb_atom('A', 1, 1)!r}\n"
        f"first = {_pdb_atom('A', 1, 1)!r}\n"
        f"second = {_pdb_atom('A', 2, 1)!r}\n"
        "if '--one-file-per-strand' in sys.argv:\n"
        "    configuration.with_name(configuration.name + '_strand_1.pdb').write_text(first)\n"
        "    configuration.with_name(configuration.name + '_strand_2.pdb').write_text(second)\n"
        "else:\n"
        "    configuration.with_name(configuration.name + '.pdb').write_text(single)\n"
    )
    monkeypatch.setattr(conversion, "TACOXDNA_ROOT", upstream)
    db = _init_test_db(monkeypatch)
    monkeypatch.setattr(converters, "context", SimpleNamespace(db=db))
    topology = FileStack.from_string("topology", "input.top")
    configuration = FileStack.from_string("configuration", "input.oxdna")
    options = OxdnaToPdbInput(
        topology=topology,
        configuration=configuration,
        one_file_per_strand=one_file_per_strand,
    )
    runner = NodeRunner(name="oxdna_to_pdb", task_id="test-single-or-strand")

    result = await converters.oxdna_to_pdb.__wrapped__(options, node_runner=runner)

    assert isinstance(result, NodeRunner)
    assert result.status == TaskStatus.COMPLETED
    assert isinstance(result.result, TacoConversionResult)
    assert result.result.converter == "oxDNA to PDB"
    assert isinstance(result.structure, StructureRecord)
    assert result.structure.model_count == 1
    model = next(record for record in db.saved if isinstance(record, ModelRecord))
    assert model.chain_count == (2 if one_file_per_strand else 1)
    chains = [record for record in db.saved if isinstance(record, ChainRecord)]
    assert len(chains) == model.chain_count
    assert len({chain.chain_id for chain in chains}) == model.chain_count
    residues = [record for record in db.saved if isinstance(record, ResidueRecord)]
    assert len(residues) == model.chain_count
    assert all(residue.variants[0].atoms for residue in residues)

    downloads = result.files
    expected_contents = (
        [_pdb_atom("A", 1, 1), _pdb_atom("A", 2, 1)]
        if one_file_per_strand
        else [_pdb_atom("A", 1, 1)]
    )
    assert len(downloads) == len(expected_contents)
    assert all(isinstance(download, FileStack) for download in downloads)
    assert [
        Path(download.get_raw(None, local_dir=tmp_path / f"downloads_{index}")).read_text()
        for index, download in enumerate(downloads)
    ] == expected_contents
    assert len(result.result.files) == len(expected_contents)


@pytest.mark.asyncio
async def test_oxdna_to_pdb_preview_failure_keeps_generated_download(monkeypatch, tmp_path, caplog):
    upstream = tmp_path / "upstream"
    (upstream / "src").mkdir(parents=True)
    (upstream / "src" / "oxDNA_PDB.py").write_text(
        "import pathlib, sys\n"
        "configuration = pathlib.Path(sys.argv[2])\n"
        "configuration.with_name(configuration.name + '.pdb').write_text('not a PDB\\n')\n"
    )
    monkeypatch.setattr(conversion, "TACOXDNA_ROOT", upstream)
    db = _init_test_db(monkeypatch)
    monkeypatch.setattr(converters, "context", SimpleNamespace(db=db))
    options = OxdnaToPdbInput(
        topology=FileStack.from_string("topology", "input.top"),
        configuration=FileStack.from_string("configuration", "input.oxdna"),
    )
    runner = NodeRunner(name="oxdna_to_pdb", task_id="test-preview-failure")

    result = await converters.oxdna_to_pdb.__wrapped__(options, node_runner=runner)

    assert isinstance(result, NodeRunner)
    assert result.status == TaskStatus.COMPLETED
    assert result.result.converter == "oxDNA to PDB"
    assert len(result.files) == 1
    downloaded = Path(result.files[0].get_raw(None, local_dir=tmp_path / "downloads"))
    assert downloaded.read_text() == "not a PDB\n"
    assert not hasattr(result, "structure")
    assert "Could not create oxDNA to PDB output preview" in caplog.text


def _run_upstream_converter(tmp_path, converter, test_dir, inputs, arguments, expected_outputs):
    work = tmp_path / converter
    work.mkdir()
    for name in inputs:
        shutil.copyfile(test_dir / name, work / name)
    command = conversion.build_command(converter, arguments(work))
    result = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr or result.stdout
    outputs = [work / name for name in expected_outputs]
    assert all(path.is_file() and path.stat().st_size for path in outputs)


@pytest.mark.parametrize(
    ("converter", "test_dir", "inputs", "arguments", "outputs"),
    [
        (
            "XYZ_oxDNA.py",
            UPSTREAM_TESTS / "XYZ_oxDNA",
            ["centerline.dat", "sequence.dat"],
            lambda work: [
                str(work / "centerline.dat"), "--supercoiling", "0.05", "--sequence",
                str(work / "sequence.dat"), "--dsDNA", "--closed",
            ],
            ["centerline.dat.top", "centerline.dat.oxdna"],
        ),
        (
            "oxDNA_LAMMPS.py",
            UPSTREAM_TESTS / "oxDNA_LAMMPS",
            ["ds.top", "ds.dat"],
            lambda work: [str(work / "ds.top"), str(work / "ds.dat")],
            ["ds.dat.lammps"],
        ),
        (
            "PDB_oxDNA.py",
            UPSTREAM_TESTS / "PDB_oxDNA",
            ["input.pdb"],
            lambda work: [str(work / "input.pdb"), "53"],
            ["input.pdb.top", "input.pdb.oxdna"],
        ),
        (
            "LAMMPS_oxDNA.py",
            UPSTREAM_TESTS / "LAMMPS_oxDNA",
            ["init_lammps.dat"],
            lambda work: [str(work / "init_lammps.dat")],
            ["init_lammps.dat.top", "init_lammps.dat.oxdna"],
        ),
    ],
)
def test_bundled_upstream_fixtures_run_real_converters(tmp_path, converter, test_dir, inputs, arguments, outputs):
    _run_upstream_converter(tmp_path, converter, test_dir, inputs, arguments, outputs)