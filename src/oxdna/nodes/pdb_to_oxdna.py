import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from simstack.core.node import node
from oxdna.models.system import OxdnaData, OxdnaPdbInput
from oxdna.nodes._helpers import _as_stack, _saved
from oxdna.util.sequence_parameters import (
    OXDNA2_SEQUENCE_PARAMETERS,
    copy_bundled_sequence_parameters,
)


@node
async def oxdna_pdb_to_oxdna(pdb_input: OxdnaPdbInput, **kwargs):
    """Convert an atomistic DNA PDB with tacoxDNA.

    Args:
        pdb_input: OxdnaPdbInput model containing the PDB file, residue direction,
            and multi-model strand option.

    Direction is the order of residues in the PDB: "35" or "53".

    SimstackResult:
        result (OxdnaData): Converted topology, configuration, and bundled sequence
            parameters.
    """
    node_runner = kwargs.get("node_runner")
    return await _convert_pdb(pdb_input, node_runner)


async def _convert_pdb(pdb_input, node_runner):
    try:
        if pdb_input.direction not in ("35", "53"):
            raise ValueError("direction must be '35' or '53'")
        converter = Path(os.environ.get("TACOXDNA_PDB_CONVERTER", "/opt/tacoxDNA/src/PDB_oxDNA.py")).resolve()
        if not converter.is_file():
            raise FileNotFoundError(f"tacoxDNA PDB converter not found: {converter}")
        with tempfile.TemporaryDirectory(prefix="pdb_to_oxdna_", dir=Path.cwd()) as temp:
            work = Path(temp)
            stack = await _as_stack(pdb_input.pdb)
            source = work / "input.pdb"
            shutil.copyfile(stack.get(local_dir=work / "upload"), source)
            command = [sys.executable, str(converter), str(source), pdb_input.direction]
            if pdb_input.models_as_strands:
                command.append("-m")
            result = subprocess.run(command, cwd=work, capture_output=True, text=True)
            if result.returncode:
                raise ValueError(f"PDB conversion failed: {result.stderr.strip() or result.stdout.strip() or result.returncode}")
            topology = Path(str(source) + ".top")
            configuration = Path(str(source) + ".oxdna")
            if not all(path.is_file() and path.stat().st_size for path in (topology, configuration)):
                raise ValueError("PDB conversion did not produce topology and configuration files")
            seq_dep_file = copy_bundled_sequence_parameters(work / OXDNA2_SEQUENCE_PARAMETERS)
            return OxdnaData(
                topology=await _saved(topology),
                configuration=await _saved(configuration),
                seq_dep_file=await _saved(seq_dep_file),
            )
    except Exception as exc:
        node_runner.error(str(exc))
        return node_runner.fail(str(exc))