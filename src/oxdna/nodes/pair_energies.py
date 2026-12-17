from pathlib import Path

from simstack.core.node import node

from oxdna.models.system import OxdnaConfigurationResult, OxdnaPairEnergies
from oxdna.nodes._helpers import _as_stack, _folder_result, _seq_dep
from oxdna.part1_md import decompose
from oxdna.part1_md.pair_energies import main as run_pair_energies
from oxdna.util.archive import unpack_directory
from oxdna.util.execution import QcFailed, finish_qc
from oxdna.util.system_dict import materialize_pair_energies


@node
async def pair_energies(energies: OxdnaPairEnergies, md: OxdnaConfigurationResult, **kwargs):
    """
    I.4 DNAnalysis pair energies and the binding-energy decomposition.

    SimstackResult:
        result (OxdnaFolderResult): Run folder with bond_energy.csv and qc.json.
    """
    node_runner = kwargs.get("node_runner")
    work = Path.cwd() / "pair_energies"
    try:
        spec = materialize_pair_energies(energies, work / "inputs")
        folder_stack = await _as_stack(md.folder)
        run = unpack_directory(folder_stack, work / "unpacked")
        code = run_pair_energies(spec, run)
        if code != 0:
            return node_runner.fail(f"DNAnalysis exited {code}")
        decompose.main(spec, run)
        qc = finish_qc(run, _seq_dep(spec, run), spec["stop_on_qc_fail"])
        return await _folder_result(spec["name"], run, qc)
    except QcFailed as exc:
        return node_runner.fail(str(exc))
    except Exception as exc:
        node_runner.error(str(exc))
        return node_runner.fail(str(exc))