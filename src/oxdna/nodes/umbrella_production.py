from pathlib import Path

from simstack.core.node import node

from oxdna.models.system import OxdnaFolderResult, OxdnaUmbrellaProduction
from oxdna.nodes._helpers import _as_stack, _folder_result
from oxdna.part2_umbrella import check_umbrella, prepare_production
from oxdna.util.archive import unpack_directory
from oxdna.util.execution import QcFailed, finish_qc, require_vmmc_version, run_oxdna_replicas
from oxdna.util.system_dict import materialize_umbrella_production


@node
async def umbrella_production(production: OxdnaUmbrellaProduction, rounds: OxdnaFolderResult, **kwargs):
    """
    II.3 Production VMMC replicas at fixed weights, then the transition checks.

    SimstackResult:
        result (OxdnaFolderResult): Production folder with one run_* per replica.
    """
    node_runner = kwargs.get("node_runner")
    work = Path.cwd() / "umbrella_production"
    try:
        require_vmmc_version()
        spec = materialize_umbrella_production(production, work / "inputs")
        folder_stack = await _as_stack(rounds.folder)
        round_folder = unpack_directory(folder_stack, work / "rounds")
        out = work / "production"
        prepare_production.main(spec, round_folder, out)
        seq_name = Path(spec["oxdna"]["seq_dep_file"]).name
        outcome = run_oxdna_replicas(out, seq_name)
        if outcome["failures"]:
            detail = "; ".join(f"{item['run']}: {item['detail']}" for item in outcome["failures"])
            return node_runner.fail(detail)
        check_umbrella.main(spec, out)
        qc = finish_qc(out, out / "run_1" / seq_name, spec["stop_on_qc_fail"])
        return await _folder_result(spec["name"], out, qc)
    except QcFailed as exc:
        return node_runner.fail(str(exc))
    except Exception as exc:
        node_runner.error(str(exc))
        return node_runner.fail(str(exc))