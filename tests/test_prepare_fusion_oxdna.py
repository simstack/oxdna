import subprocess

import numpy as np
import pytest

from oxdna.models.biomolecular_sequences import NucleicAcidStrand
from oxdna.nodes.prepare_fusion_oxdna import duplex_inputs
from taxcoxDNA.util.conversion import build_command


def strand(sequence, **kwargs):
    return NucleicAcidStrand(sequence_id="test", sequence=sequence, molecule_type="DNA", **kwargs)


@pytest.mark.parametrize("a,b,message", [
    ([], [strand("AC")], "exactly one"),
    ([strand("AC"), strand("AC")], [strand("GT")], "exactly one"),
    ([strand("AC", circular=True)], [strand("GT")], "linear DNA"),
    ([strand("AN")], [strand("NT")], "canonical"),
    ([strand("A")], [strand("T")], "at least two"),
    ([strand("ACGT")], [strand("ACG")], "reverse complements"),
    ([strand("ACGT")], [strand("AAAA")], "reverse complements"),
])
def test_unsupported_systems_are_rejected(a, b, message):
    with pytest.raises(ValueError, match=message):
        duplex_inputs(a, b)


def test_generated_centerline_runs_real_converter(tmp_path):
    sequence = "ACGTACGA"
    other = "TCGTACGT"
    centerline, primary = duplex_inputs([strand(sequence.lower())], [strand(other)])
    xyz = tmp_path / "centerline.xyz"
    seq = tmp_path / "sequence.txt"
    xyz.write_text(centerline)
    seq.write_text(primary)
    command = build_command("XYZ_oxDNA.py", [str(xyz), "--open", "--dsDNA", "--sequence", str(seq), "--seed", "0"])
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    topology = (tmp_path / "centerline.xyz.top").read_text().splitlines()
    config = (tmp_path / "centerline.xyz.oxdna").read_text().splitlines()
    assert topology[0].split() == [str(2 * len(sequence)), "2"]
    assert "".join(line.split()[1] for line in topology[1:1 + len(sequence)]) == sequence
    assert "".join(line.split()[1] for line in topology[1 + len(sequence):]) == other
    coordinates = np.array([[float(x) for x in line.split()] for line in config[3:]])
    assert coordinates.shape == (2 * len(sequence), 15)
    assert np.isfinite(coordinates).all()