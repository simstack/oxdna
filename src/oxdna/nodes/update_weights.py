from pathlib import Path

from simstack.core.node import node

from oxdna.models.system import OxdnaFolderResult, OxdnaWeightUpdate
from oxdna.nodes._helpers import _as_stack, _folder_result, _weight_overrides
from oxdna.part2_umbrella.update_weights import main as apply_weight_update
from oxdna.util.archive import unpack_directory
from oxdna.util.execution import QcFailed, finish_qc
from oxdna.util.oxdna_io import read_json, write_json
from oxdna.util.system_dict import file_name


@node
async def update_weights(update: OxdnaWeightUpdate, round_result: OxdnaFolderResult, **kwargs):
    """
    II.2 Suggest new umbrella weights from the round that just finished.

    The node accepts the suggestion. An accepted weights file replaces individual
    states when use_weight_overrides is true.

    SimstackResult:
        result (OxdnaFolderResult): Round folder with the new wfile.txt and convergence.json.
    """
    node_runner = kwargs.get("node_runner")
    work = Path.cwd() / "update_weights"
    try:
        folder_stack = await _as_stack(round_result.folder)
        folder = unpack_directory(folder_stack, work / "unpacked")
        overrides = await _weight_overrides(update, work)
        apply_weight_update(
            folder,
            update.weight_cap,
            accept=True,
            min_transitions=update.min_transitions,
            overrides=overrides,
        )
        convergence = read_json(folder / "convergence.json")
        warnings = [] if convergence["converged"] else ["weight tuning has not converged"]
        write_json(folder / "qc.json", {
            "step": "update_weights",
            "status": "ok" if convergence["converged"] else "warn",
            "problems": [],
            "warnings": warnings,
            "converged": convergence["converged"],
        })
        seq_name = file_name(update.seq_dep_file, "seq_dep_file")
        qc = finish_qc(folder, folder / "run_1" / seq_name, update.stop_on_qc_fail)
        return await _folder_result(update.name, folder, qc)
    except QcFailed as exc:
        return node_runner.fail(str(exc))
    except Exception as exc:
        node_runner.error(str(exc))
        return node_runner.fail(str(exc))