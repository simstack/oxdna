from simstack.models import FileStack

from oxdna.models.system import OxdnaData


def test_oxdna_data_uses_the_oxdna_field():
    assert OxdnaData.ui_schema()["ui:field"] == "OxdnaField"


def test_oxdna_data_keeps_legacy_topology_configuration_constructor(tmp_path):
    topology = tmp_path / "topology.top"
    configuration = tmp_path / "configuration.dat"
    topology.write_text("topology")
    configuration.write_text("configuration")

    result = OxdnaData(
        topology=FileStack.from_local_file(topology, in_memory=True),
        configuration=FileStack.from_local_file(configuration, in_memory=True),
    )

    assert result.seq_dep_file is None
