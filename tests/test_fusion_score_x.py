from importlib import import_module

import numpy as np
import pytest
from simstack.core.context import context
from simstack.models import FileListModel, FileStack

from oxdna.models.fusion_score import OxdnaFusionScoreXInput
from oxdna.nodes.oxdna_fusion_score import _reset_work_directory
from oxdna.testing.yls6 import example_dir
from oxdna.util.fusion_score import native_decomposition_context, native_overlap_pairs
from oxdna.util.oxdna_io import read_configuration, read_topology
from taxcoxDNA.models.converters import TacoConversionResult

fusion_score = import_module("oxdna.nodes.oxdna_fusion_score")


def _install_file_stack_lookup(request, lookup):
    previous_initialized = object.__getattribute__(context, "_initialized")
    previous_db = object.__getattribute__(context, "_db")
    object.__setattr__(context, "_db", lookup)
    object.__setattr__(context, "_initialized", True)

    def restore_context():
        object.__setattr__(context, "_db", previous_db)
        object.__setattr__(context, "_initialized", previous_initialized)

    request.addfinalizer(restore_context)


def _yls6_input():
    root = example_dir()
    return OxdnaFusionScoreXInput(
        topology=FileStack.from_local_file(root / "YLs6.top", in_memory=True),
        configuration=FileStack.from_local_file(root / "YLs6.dat", in_memory=True),
    )


def test_native_uploads_can_be_staged_twice_in_same_workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sibling = tmp_path / "fusion_score_x_sibling"
    sibling.mkdir()
    sibling_file = sibling / "keep.txt"
    sibling_file.write_text("unrelated")
    files = _yls6_input()
    workspace = tmp_path / "fusion_score_x"

    for run in range(2):
        workspace.mkdir(exist_ok=True)
        stale_output = workspace / "stale-output.txt"
        stale_output.write_text(f"run {run}")
        _reset_work_directory(workspace)
        assert not stale_output.exists()

        inputs = workspace / "inputs"
        inputs.mkdir()
        topology_path = files.topology.get_raw(None, local_dir=inputs)
        configuration_path = files.configuration.get_raw(None, local_dir=inputs)
        assert topology_path.read_bytes() == (example_dir() / "YLs6.top").read_bytes()
        assert configuration_path.read_bytes() == (example_dir() / "YLs6.dat").read_bytes()

    assert sibling_file.read_text() == "unrelated"


@pytest.mark.asyncio
async def test_pdb_conversion_file_resolves_id_only_file_list(request):
    text_file = FileStack.from_string("metadata", "metadata.txt")
    pdb_file = FileStack.from_string("structure", "structure.PDB")
    file_list = FileListModel(elements=[text_file.id, pdb_file.id])
    lookup_order = [text_file, pdb_file]

    class FileStackLookup:
        def __init__(self):
            self.found_ids = []

        async def find_one(self, model, query):
            assert model is FileStack
            stack = lookup_order[len(self.found_ids)]
            self.found_ids.append(stack.id)
            return stack

    lookup = FileStackLookup()
    _install_file_stack_lookup(request, lookup)
    conversion = TacoConversionResult(converter="oxdna_to_pdb", files=file_list)

    pdb_file = await fusion_score._pdb_conversion_file(conversion)

    assert pdb_file.name == "structure.PDB"
    assert lookup.found_ids == file_list.elements


@pytest.mark.asyncio
@pytest.mark.parametrize("names", [[], ["one.pdb", "two.PDB"]])
async def test_pdb_conversion_file_requires_exactly_one_pdb(request, names):
    stacks = [FileStack.from_string("structure", name) for name in names]
    file_list = FileListModel(elements=[stack.id for stack in stacks])

    class FileStackLookup:
        def __init__(self):
            self.index = 0

        async def find_one(self, model, query):
            assert model is FileStack
            stack = stacks[self.index]
            self.index += 1
            return stack

    _install_file_stack_lookup(request, FileStackLookup())
    conversion = TacoConversionResult(converter="oxdna_to_pdb", files=file_list)

    with pytest.raises(ValueError, match=f"produced {len(names)} PDB files; expected one"):
        await fusion_score._pdb_conversion_file(conversion)


def test_native_yls6_inputs_map_the_six_expected_particle_pairs():
    inputs = _yls6_input()
    root = example_dir()
    topology = read_topology(root / "YLs6.top")
    box, configuration = read_configuration(root / "YLs6.dat")

    pairs, box_size = native_overlap_pairs(topology, box, configuration, inputs)

    strand_a = topology["strands"][inputs.sticky_strand_a]
    strand_b = topology["strands"][inputs.sticky_strand_b]
    expected = [(strand_a[11 - index], strand_b[index]) for index in range(6)]
    assert pairs == expected
    assert len(pairs) == 6
    assert box_size == 50.0
    assert np.array_equal(box, [box_size] * 3)

    decomposition = native_decomposition_context(topology, box, configuration, inputs)
    assert decomposition["partner_a_strands"] == inputs.partner_a_strands
    assert decomposition["partner_b_strands"] == inputs.partner_b_strands
    assert decomposition["sticky_length_a"] == len(inputs.sticky_sequence_a)
    assert decomposition["sticky_length_b"] == len(inputs.sticky_sequence_b)
    assert decomposition["duplex_a_ids"] == strand_a[:len(inputs.sticky_sequence_a)]
    assert decomposition["duplex_b_ids"] == strand_b[:len(inputs.sticky_sequence_b) + 1]


def test_native_input_rejects_overlapping_partner_assignments():
    root = example_dir()
    topology = FileStack.from_local_file(root / "YLs6.top", in_memory=True)
    configuration = FileStack.from_local_file(root / "YLs6.dat", in_memory=True)

    with pytest.raises(ValueError, match="must be disjoint"):
        OxdnaFusionScoreXInput(
            topology=topology,
            configuration=configuration,
            partner_a_strands=[1, 2, 3],
            partner_b_strands=[3, 4, 5],
        )


@pytest.mark.parametrize(
    ("box", "configuration", "error"),
    [
        ([50.0, 50.0, 51.0], None, "cubic box"),
        (None, "missing_particle", "particle count"),
    ],
)
def test_native_yls6_inputs_reject_invalid_geometry(box, configuration, error):
    inputs = _yls6_input()
    root = example_dir()
    topology = read_topology(root / "YLs6.top")
    input_box, input_configuration = read_configuration(root / "YLs6.dat")
    if box is None:
        box = input_box
    if configuration == "missing_particle":
        configuration = input_configuration[:-1]
    elif configuration is None:
        configuration = input_configuration

    with pytest.raises(ValueError, match=error):
        native_overlap_pairs(topology, box, configuration, inputs)