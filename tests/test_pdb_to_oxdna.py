from pathlib import Path
from types import SimpleNamespace
from importlib import import_module
from inspect import signature

import pytest
from simstack.models import FileStack

from oxdna.models.system import OxdnaData, OxdnaPdbInput
from oxdna.util.sequence_parameters import OXDNA2_SEQUENCE_PARAMETERS

workflow = import_module("oxdna.nodes.pdb_to_oxdna")


class Runner:
    def error(self, message):
        self.message = message

    def fail(self, message):
        return message


def test_node_input_is_a_model():
    parameters = signature(workflow.oxdna_pdb_to_oxdna).parameters
    assert list(parameters) == ["pdb_input", "kwargs"]
    assert parameters["pdb_input"].annotation is OxdnaPdbInput
    assert parameters["kwargs"].kind is parameters["kwargs"].VAR_KEYWORD


def test_pdb_input_model_serializes_file_and_options(tmp_path):
    source = tmp_path / "input.pdb"
    source.write_text("PDB input")
    pdb_input = OxdnaPdbInput(
        pdb=FileStack.from_local_file(source, in_memory=True),
        direction="35",
    )

    serialized = pdb_input.model_dump(mode="json", exclude={"pdb": {"content"}})

    assert serialized["field_name"] == "OxdnaPdbInput"
    assert serialized["pdb"]["name"] == "input.pdb"
    assert serialized["direction"] == "35"
    assert serialized["models_as_strands"] is False


@pytest.mark.asyncio
async def test_conversion_saves_both_files(monkeypatch, tmp_path):
    converter = tmp_path / "converter.py"
    converter.touch()
    monkeypatch.setenv("TACOXDNA_PDB_CONVERTER", str(converter))
    source = tmp_path / "input.pdb"
    source.write_text("PDB input")

    class Stack:
        def get(self, local_dir):
            return source

    async def as_stack(value):
        return Stack()

    saved = []

    async def save(path):
        saved.append(path.read_text())
        return FileStack.from_local_file(path, in_memory=True)

    def run(command, cwd, **kwargs):
        assert command[-2:] == ["53", "-m"]
        assert Path(command[2]).read_text() == "PDB input"
        (cwd / "input.pdb.top").write_text("topology")
        (cwd / "input.pdb.oxdna").write_text("configuration")
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(workflow, "_as_stack", as_stack)
    monkeypatch.setattr(workflow, "_saved", save)
    monkeypatch.setattr(workflow.subprocess, "run", run)
    pdb_input = OxdnaPdbInput(pdb=FileStack.from_local_file(source, in_memory=True), direction="53", models_as_strands=True)
    result = await workflow._convert_pdb(pdb_input, Runner())
    assert isinstance(result, OxdnaData)
    bundled_parameters = (
        Path(__file__).parents[1] / "src" / "oxdna" / "data" / OXDNA2_SEQUENCE_PARAMETERS
    ).read_text()
    assert saved == ["topology", "configuration", bundled_parameters]
    assert result.seq_dep_file is not None


@pytest.mark.asyncio
async def test_invalid_direction_fails(tmp_path):
    runner = Runner()
    source = tmp_path / "input.pdb"
    source.write_text("PDB input")
    pdb_input = OxdnaPdbInput(pdb=FileStack.from_local_file(source, in_memory=True), direction="bad")
    assert pdb_input.models_as_strands is False
    result = await workflow._convert_pdb(pdb_input, runner)
    assert "direction must be" in result


@pytest.mark.asyncio
async def test_converter_failure_is_reported(monkeypatch, tmp_path):
    converter = tmp_path / "converter.py"
    converter.touch()
    source = tmp_path / "input.pdb"
    source.touch()
    monkeypatch.setenv("TACOXDNA_PDB_CONVERTER", str(converter))

    async def as_stack(value):
        return SimpleNamespace(get=lambda local_dir: source)

    monkeypatch.setattr(workflow, "_as_stack", as_stack)
    monkeypatch.setattr(workflow.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stderr="bad PDB", stdout=""))
    pdb_input = OxdnaPdbInput(pdb=FileStack.from_local_file(source, in_memory=True), direction="35")
    result = await workflow._convert_pdb(pdb_input, Runner())
    assert "bad PDB" in result