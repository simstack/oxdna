from pathlib import Path

from simstack.core.node import node

from oxdna.models.system import OxdnaFolderResult, OxdnaUmbrellaTune
from oxdna.nodes._helpers import _as_stack, _folder_result, _weight_overrides
from oxdna.part2_umbrella.update_weights import main as apply_weight_update
from oxdna.util.archive import unpack_directory
from oxdna.util.execution import QcFailed, finish_qc, require_vmmc_version, run_oxdna_replicas
from oxdna.util.oxdna_io import read_json, write_json
from oxdna.util.system_dict import file_name


@node
async def umbrella_tune(tune: OxdnaUmbrellaTune, fragment_result: OxdnaFolderResult, **kwargs):
    """
    II.2 Repeat a VMMC round and a weight update until convergence or max_rounds.

    SimstackResult:
        result (OxdnaFolderResult): Round folder with the weights of the last round.
    """
    node_runner = kwargs.get("node_runner")
    work = Path.cwd() / "umbrella_tune"
    try:
        require_vmmc_version()
        folder_stack = await _as_stack(fragment_result.folder)
        folder = unpack_directory(folder_stack, work / "unpacked")
        if tune.max_rounds < 1:
            raise ValueError(f"max_rounds must be >= 1, got {tune.max_rounds}")
        seq_name = file_name(tune.seq_dep_file, "seq_dep_file")
        overrides = await _weight_overrides(tune, work)
        converged = False
        for _ in range(int(tune.max_rounds)):
            outcome = run_oxdna_replicas(folder, seq_name)
            if outcome["failures"]:
                detail = "; ".join(f"{item['run']}: {item['detail']}" for item in outcome["failures"])
                return node_runner.fail(detail)
            apply_weight_update(
                folder,
                tune.weight_cap,
                accept=True,
                min_transitions=tune.min_transitions,
                overrides=overrides,
            )
            converged = bool(read_json(folder / "convergence.json")["converged"])
            if converged:
                break
        warnings = [] if converged else [f"not converged after {tune.max_rounds} rounds"]
        write_json(folder / "qc.json", {
            "step": "umbrella_tune",
            "status": "ok" if converged else "warn",
            "problems": [],
            "warnings": warnings,
            "converged": converged,
            "max_rounds": tune.max_rounds,
        })
        qc = finish_qc(folder, folder / "run_1" / seq_name, tune.stop_on_qc_fail)
        return await _folder_result(tune.name, folder, qc)
    except QcFailed as exc:
        return node_runner.fail(str(exc))
    except Exception as exc:
        node_runner.error(str(exc))
        return node_runner.fail(str(exc))