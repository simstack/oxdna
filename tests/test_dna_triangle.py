import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts.generate_dna_triangle import (
    BASE_RISE,
    FENE_LIMIT,
    PDB_CLASH_CUTOFF,
    SEQUENCES,
    TRIANGLE_SIDE,
    find_base_clashes,
)


PROJECT_ROOT = Path(__file__).parents[1]
GENERATOR = PROJECT_ROOT / "scripts" / "generate_dna_triangle.py"


def _read_oxdna(topology_path, configuration_path):
    topology_lines = topology_path.read_text().splitlines()
    nucleotide_count, strand_count = map(int, topology_lines[0].split())
    topology = [line.split() for line in topology_lines[1:]]
    assert len(topology) == nucleotide_count
    assert strand_count == 3

    configuration_lines = configuration_path.read_text().splitlines()
    configuration = np.array([[float(value) for value in line.split()] for line in configuration_lines[3:]])
    assert configuration.shape == (nucleotide_count, 15)
    return topology, configuration


def _five_to_three_ids(topology, strand_id):
    end = next(index for index, row in enumerate(topology) if int(row[0]) == strand_id and int(row[3]) == -1)
    ids = []
    current = end
    while current != -1:
        ids.append(current)
        current = int(topology[current][2])
    return ids


def _backbone_sites(configuration):
    position = configuration[:, :3]
    a1 = configuration[:, 3:6]
    a3 = configuration[:, 6:9]
    return position - 0.34 * a1 + 0.3408 * np.cross(a3, a1)


def _pdb_atom(serial, atom_name, residue_index, x, y, z):
    return (
        f"ATOM  {serial:5d} {atom_name:>4s} ADE A{residue_index:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}          C "
    )


def _read_pdb_sequences(pdb_path):
    chains = {}
    residue_keys = {}
    for line in pdb_path.read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        chain = line[21:22]
        residue_key = (chain, line[22:26].strip())
        residue_keys.setdefault(residue_key, line[17:20].strip())
        chains.setdefault(chain, [])
        if residue_key not in [(chain, residue) for residue in chains[chain]]:
            chains[chain].append(line[22:26].strip())
    base_codes = {"DA": "A", "DC": "C", "DG": "G", "DT": "T"}
    return {
        chain: "".join(base_codes[residue_keys[(chain, residue)]] for residue in residue_ids)
        for chain, residue_ids in chains.items()
    }


def test_cli_writes_open_oxdna_triangle_and_taxcoxDNA_pdb(tmp_path):
    result = subprocess.run(
        [sys.executable, str(GENERATOR), "--output-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "Unrelaxed open triangular seed" in result.stdout
    assert f"Base-atom clashes below {PDB_CLASH_CUTOFF:.1f} A:" in result.stdout

    topology_path = tmp_path / "dna_triangle.top"
    configuration_path = tmp_path / "dna_triangle.oxdna"
    pdb_path = tmp_path / "dna_triangle.oxdna.pdb"
    assert topology_path.is_file()
    assert configuration_path.is_file()
    assert pdb_path.is_file()
    topology, configuration = _read_oxdna(topology_path, configuration_path)

    strand_ids = {name: _five_to_three_ids(topology, index) for index, name in enumerate(("A", "B", "C"), start=1)}
    for name, ids in strand_ids.items():
        assert "".join(topology[index][1] for index in ids) == SEQUENCES[name]
        assert len(ids) == len(SEQUENCES[name])

    for index, row in enumerate(topology):
        assert len(row) == 4
        n3, n5 = int(row[2]), int(row[3])
        if n3 != -1:
            assert int(topology[n3][3]) == index
        if n5 != -1:
            assert int(topology[n5][2]) == index

    pair_groups = [
        list(zip(strand_ids["A"][0:5], reversed(strand_ids["B"][0:5]))),
        list(zip(strand_ids["A"][12:17], reversed(strand_ids["C"][0:5]))),
        list(zip(strand_ids["B"][5:14], reversed(strand_ids["C"][13:22]))),
    ]
    hydrogen_bond_sites = configuration[:, :3] + 0.4 * configuration[:, 3:6]
    for pair_group, expected_length in zip(pair_groups, (5, 5, 9)):
        assert len(pair_group) == expected_length
        for first, second in pair_group:
            distance = np.linalg.norm(hydrogen_bond_sites[first] - hydrogen_bond_sites[second])
            assert distance < 0.75
            assert configuration[first, 3:6] @ configuration[second, 3:6] < -0.5

    # The three original duplex blocks remain straight and the triangle is expanded.
    a_ids = strand_ids["A"]
    b_ids = strand_ids["B"]
    center_ab = configuration[a_ids[:5], :3] + 0.6 * configuration[a_ids[:5], 3:6]
    center_ac = configuration[a_ids[12:17], :3] + 0.6 * configuration[a_ids[12:17], 3:6]
    center_bc = configuration[b_ids[5:14], :3] + 0.6 * configuration[b_ids[5:14], 3:6]
    for centerline in (center_ab, center_ac, center_bc):
        rises = np.linalg.norm(np.diff(centerline, axis=0), axis=1)
        assert np.allclose(rises, BASE_RISE, atol=1e-6)

    h1 = center_ac[0]
    h2 = center_ab[0]
    ac_direction = (center_ac[-1] - center_ac[0]) / (4.0 * BASE_RISE)
    h3 = h1 + TRIANGLE_SIDE * ac_direction
    vertices = np.array([h1, h2, h3])
    area = 0.5 * np.linalg.norm(np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0]))
    assert np.isclose(area, math.sqrt(3.0) * TRIANGLE_SIDE**2 / 4.0, atol=1e-5)
    assert np.allclose(
        [np.linalg.norm(vertices[0] - vertices[1]), np.linalg.norm(vertices[1] - vertices[2]),
         np.linalg.norm(vertices[2] - vertices[0])],
        TRIANGLE_SIDE,
        atol=1e-5,
    )

    backbone = _backbone_sites(configuration)
    bonds = [
        np.linalg.norm(backbone[index] - backbone[int(row[2])])
        for index, row in enumerate(topology)
        if int(row[2]) != -1
    ]
    assert max(bonds) < FENE_LIMIT
    assert min(bonds) > 0.2

    junctions = [
        (a_ids[4], a_ids[5]),
        (a_ids[11], a_ids[12]),
        (b_ids[4], b_ids[5]),
        (strand_ids["C"][4], strand_ids["C"][5]),
        (strand_ids["C"][12], strand_ids["C"][13]),
    ]
    for first, second in junctions:
        distance = np.linalg.norm(backbone[first] - backbone[second])
        assert 0.2 < distance < FENE_LIMIT

    assert _read_pdb_sequences(pdb_path) == SEQUENCES
    clashes = find_base_clashes(pdb_path)
    assert f"Base-atom clashes below {PDB_CLASH_CUTOFF:.1f} A: {len(clashes)}" in result.stdout


def test_base_clash_detector_reports_close_atoms_from_distinct_residues(tmp_path):
    pdb_path = tmp_path / "clash.pdb"
    pdb_path.write_text(
        "\n".join(
            [
                _pdb_atom(1, "C1", 1, 0.0, 0.0, 0.0),
                _pdb_atom(2, "N1", 2, 1.5, 0.0, 0.0),
            ]
        )
        + "\n"
    )

    clashes = find_base_clashes(pdb_path)
    assert len(clashes) == 1
    assert np.isclose(clashes[0][0], 1.5)