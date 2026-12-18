import json

import pytest

from oxdna.models.biomolecular_sequences import NucleicAcidStrand
from oxdna.models.build_complex import BuildComplexSettings
from oxdna.util.build_complex import (
    annealing_schedule,
    build_complex_system,
    prepare_complex,
    run_annealing,
)


def strand(identifier, sequence, molecule_type="DNA", circular=False):
    return NucleicAcidStrand(
        sequence_id=identifier,
        sequence=sequence,
        molecule_type=molecule_type,
        circular=circular,
    )


def settings(**overrides):
    values = {
        "name": "test_complex",
        "salt_M": 0.5,
        "start_temperature_C": 60.0,
        "end_temperature_C": 20.0,
        "annealing_stages": 3,
        "steps_per_stage": 123,
        "trap_stiffness": 0.2,
        "trap_r0": 1.2,
        "print_conf_interval": 10,
    }
    values.update(overrides)
    return BuildComplexSettings(**values)


def test_build_complex_creates_one_topology_and_maps_all_complementary_contacts():
    topology, configuration, pairs, assignments, box_size = build_complex_system(
        [strand("a", "AACGTA"), strand("b", "TACGTT")],
    )

    assert len(topology["base"]) == 12
    assert set(topology["strands"]) == {1, 2}
    assert configuration.shape == (12, 15)
    assert pairs == [(index, 11 - index) for index in range(6)]
    assert len(assignments[0]["contacts"]) == 6
    assert assignments[0]["selected"] is True
    assert box_size > 0
    assert len({particle for pair in pairs for particle in pair}) == 12


def test_pair_selection_prefers_longer_runs_and_never_reuses_a_strand():
    _, _, pairs, assignments, _ = build_complex_system(
        [strand("long", "AAAAAAAA"), strand("six", "TTTTTT"), strand("four", "TTTT")],
    )

    assert assignments[0]["selected"] is True
    assert assignments[0]["strand_b_sequence_id"] == "six"
    assert assignments[1]["selected"] is False
    assert assignments[1]["selection_reason"] == "strand_already_assigned"
    assert len(pairs) == 6
    assert len({particle for pair in pairs for particle in pair}) == 12


def test_mismatches_and_overhangs_only_create_complementary_restraints():
    _, _, mismatch_pairs, mismatch_assignments, _ = build_complex_system(
        [strand("a", "ACGTA"), strand("b", "TACAT")],
    )
    _, _, overhang_pairs, overhang_assignments, _ = build_complex_system(
        [strand("a", "AACGTA"), strand("b", "TTACGTT")],
    )

    assert 0 < len(mismatch_pairs) < 5
    assert len(mismatch_assignments[0]["contacts"]) == len(mismatch_pairs)
    assert len(overhang_pairs) == 6
    assert len(overhang_assignments[0]["contacts"]) == 6


@pytest.mark.parametrize(
    "strands, message",
    [
        ([strand("only", "AT")], "at least two"),
        ([strand("a", "AT", molecule_type="RNA"), strand("b", "AT")], "DNA"),
        ([strand("a", "AT", circular=True), strand("b", "AT")], "linear"),
        ([strand("a", "AN"), strand("b", "NT")], "canonical"),
        ([strand("a", "AAAA"), strand("b", "AAAA")], "complementary contacts"),
    ],
)
def test_invalid_complex_inputs_are_rejected(strands, message):
    with pytest.raises(ValueError, match=message):
        build_complex_system(strands)


def test_annealing_schedule_includes_exact_endpoints_and_validates_stage_count():
    assert annealing_schedule(60.0, 20.0, 3) == [60.0, 40.0, 20.0]
    assert annealing_schedule(20.0, 20.0, 2) == [20.0, 20.0]
    with pytest.raises(ValueError, match="at least two"):
        annealing_schedule(60.0, 20.0, 1)


def test_annealing_stages_use_requested_steps_and_preserve_restart_configuration(tmp_path):
    prepared = prepare_complex(
        tmp_path / "prepared",
        [strand("a", "AACGTA"), strand("b", "TACGTT")],
        settings(),
    )
    alignment = json.loads((tmp_path / "prepared" / "alignment.json").read_text())
    assert alignment["restraint_count"] == 6
    assert prepared["trap_path"].read_text().count("type = mutual_trap") == 12
    calls = []

    def fake_run(stage, executable):
        calls.append((stage, executable))
        (stage / "last_conf.dat").write_text(f"configuration from {stage.name}\n")
        (stage / "oxdna.log").write_text(
            f"END OF THE SIMULATION {prepared['seq_dep_path'].name}\n",
        )
        return 0

    final_configuration = run_annealing(prepared, settings(), "test-oxDNA", runner=fake_run)

    assert len(calls) == 3
    assert final_configuration == tmp_path / "prepared" / "stage_0003" / "last_conf.dat"
    assert (tmp_path / "prepared" / "stage_0001" / "input").read_text().count("steps = 123") == 1
    assert "T = 60C" in (tmp_path / "prepared" / "stage_0001" / "input").read_text()
    assert "T = 20C" in (tmp_path / "prepared" / "stage_0003" / "input").read_text()
    assert "external_forces_file = ../mutual_trap.txt" in (
        tmp_path / "prepared" / "stage_0001" / "input"
    ).read_text()
    assert "refresh_vel = 1" in (tmp_path / "prepared" / "stage_0001" / "input").read_text()
    assert "refresh_vel = 0" in (tmp_path / "prepared" / "stage_0002" / "input").read_text()
    assert (
        tmp_path / "prepared" / "stage_0002" / "start.dat"
    ).read_text() == (tmp_path / "prepared" / "stage_0001" / "last_conf.dat").read_text()
    assert final_configuration.read_text().startswith("configuration from stage_0003")


def test_failed_annealing_stage_stops_the_sequence(tmp_path):
    prepared = prepare_complex(
        tmp_path / "prepared",
        [strand("a", "AACGTA"), strand("b", "TACGTT")],
        settings(),
    )
    calls = []

    def failing_run(stage, executable):
        calls.append(stage)
        (stage / "oxdna.log").write_text(f"failed {prepared['seq_dep_path'].name}\n")
        return 2

    with pytest.raises(RuntimeError, match="oxDNA exited 2"):
        run_annealing(prepared, settings(), "test-oxDNA", runner=failing_run)

    assert len(calls) == 1
    assert not (tmp_path / "prepared" / "stage_0002").exists()