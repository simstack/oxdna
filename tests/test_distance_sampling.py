import numpy as np
import pytest

from oxdna.part2_umbrella.distance_sampling import (
    geometry_from_fusion,
    read_trajectory,
    render_com_force,
    render_md_input,
    sampling_box_size,
    separation_targets,
    translated_window,
    wham,
)
from oxdna.util.sequence_parameters import OXDNA2_SEQUENCE_PARAMETERS


def _fused_fixture():
    topology = {
        "base": np.asarray(["A"] * 12),
        "strands": {
            1: [0, 1, 2],
            2: [3, 4, 5],
            3: [6, 7, 8],
            4: [9, 10, 11],
        },
    }
    configuration = np.zeros((12, 15), dtype=float)
    for strand, (x, y) in enumerate(((-0.5, 0), (-0.5, 1), (0.5, 0), (0.5, 1))):
        ids = topology["strands"][strand + 1]
        configuration[ids, :3] = [
            (x, y, -2),
            (x, y, 0),
            (x, y, 2),
        ]
        configuration[ids, 3] = 1
        configuration[ids, 7] = 1
    preparation = {
        "partner_a_strands": [1, 2],
        "partner_b_strands": [3, 4],
        "designed_pairs": [[0, 6], [1, 7], [2, 8]],
    }
    return topology, configuration, np.asarray([50.0, 50.0, 50.0]), preparation


def test_geometry_and_windows_move_partners_perpendicular_without_distorting_them():
    topology, configuration, box, preparation = _fused_fixture()
    geometry = geometry_from_fusion(topology, configuration, box, preparation)
    targets = separation_targets(geometry["initial_distance"], 5.0, 3)

    assert targets == pytest.approx([1.0, 3.0, 5.0])
    assert abs(float(geometry["axis"] @ geometry["direction"])) < 1e-12
    moved = translated_window(configuration, geometry, 4.0, 50.0)
    center_a = moved[geometry["ids_a"], :3].mean(axis=0)
    center_b = moved[geometry["ids_b"], :3].mean(axis=0)
    assert np.linalg.norm(center_b - center_a) == pytest.approx(4.0)
    assert sampling_box_size(box, moved, 40.0) >= 90.0
    assert (center_b - center_a) @ geometry["axis"] == pytest.approx(
        geometry["axial_component"]
    )
    for ids in (geometry["ids_a"], geometry["ids_b"]):
        assert np.linalg.norm(moved[ids[0], :3] - moved[ids[1], :3]) == pytest.approx(
            np.linalg.norm(configuration[ids[0], :3] - configuration[ids[1], :3])
        )
    assert moved[:, 3:9] == pytest.approx(configuration[:, 3:9])


def test_degenerate_or_too_short_distance_windows_fail_clearly():
    with pytest.raises(ValueError, match="at least two windows"):
        separation_targets(1.0, 5.0, 1)
    with pytest.raises(ValueError, match="must exceed"):
        separation_targets(1.0, 1.0, 2)

    topology, configuration, box, preparation = _fused_fixture()
    preparation["designed_pairs"] = [[0, 6]]
    with pytest.raises(ValueError, match="at least two designed pairs"):
        geometry_from_fusion(topology, configuration, box, preparation)
    preparation["designed_pairs"] = [[0, 6], [0, 6], [0, 6]]
    with pytest.raises(ValueError, match="degenerate designed-pair midpoints"):
        geometry_from_fusion(topology, configuration, box, preparation)


def test_com_force_and_cpu_input_use_native_distance_restraints():
    force = render_com_force(np.asarray([0, 1]), np.asarray([2, 3]), 4.5, 6.0)
    assert force.count("type = COM") == 2
    assert force.count("stiff = 3") == 2
    assert force.count("r0 = 4.5") == 2
    assert "com_list = 0,1\nref_list = 2,3" in force
    assert "com_list = 2,3\nref_list = 0,1" in force
    input_text = render_md_input(0.15, 25, OXDNA2_SEQUENCE_PARAMETERS, 42, 10000, 2000, 100)
    assert "backend = CPU" in input_text
    assert "fix_diffusion = true" in input_text
    assert f"seq_dep_file = {OXDNA2_SEQUENCE_PARAMETERS}" in input_text
    assert "external_forces_file = distance_spring.txt" in input_text
    assert "seed = 42" in input_text


def test_trajectory_parser_accepts_frames_and_rejects_truncation(tmp_path):
    frame = "t = 0\nb = 50 50 50\nE = 0 0 0\n" + " ".join(["0"] * 15) + "\n"
    trajectory = tmp_path / "trajectory.dat"
    trajectory.write_text(frame + frame.replace("t = 0", "t = 10"))
    frames = read_trajectory(trajectory, 1)
    assert [time for time, _, _ in frames] == [0, 10]
    assert frames[0][2].shape == (1, 15)

    trajectory.write_text("t = 0\nb = 50 50 50\nE = 0 0 0\n")
    with pytest.raises(ValueError, match="has 0 particles; expected 1"):
        read_trajectory(trajectory, 1)

    trajectory.write_text("t = 0\nb = 50 50 50\nE = 0 0 0\n" + " ".join(["0"] * 14) + "\n")
    with pytest.raises(ValueError, match="malformed particle records"):
        read_trajectory(trajectory, 1)


def test_wham_recovers_known_profile_and_rejects_disconnected_windows():
    rng = np.random.default_rng(42)
    targets = np.linspace(3.0, 5.0, 5)
    spring_stiffness = 2.0
    underlying_stiffness = 4.0
    samples = []
    for target in targets:
        mean = (underlying_stiffness * 4.0 + spring_stiffness * target) / (
            underlying_stiffness + spring_stiffness
        )
        std = np.sqrt(1 / (underlying_stiffness + spring_stiffness))
        samples.append(rng.normal(mean, std, 12000))
    result = wham(samples, targets, spring_stiffness, beta=1.0, bins=100)
    expected = 0.5 * underlying_stiffness * (result["centers"] - 4.0) ** 2
    mask = np.isfinite(result["free_energy"]) & (np.abs(result["centers"] - 4.0) < 0.7)
    assert result["free_energy"][mask] == pytest.approx(expected[mask], abs=0.3)
    assert np.all(np.isfinite(result["probability"]))

    sparse = wham([[1.0, 1.1, 1.2], [1.2, 1.3, 1.4]], [1.1, 1.3], 1.0, beta=1.0, bins=20)
    assert np.isnan(sparse["free_energy"]).any()

    with pytest.raises(ValueError, match="disconnected histogram overlap"):
        wham([[1.0, 1.1], [10.0, 10.1]], [1.0, 10.0], 1.0, beta=1.0, bins=20)