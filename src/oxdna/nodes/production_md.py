from pathlib import Path

from simstack.core.node import node

from oxdna.models.system import OxdnaConfigurationResult, OxdnaProduction
from oxdna.nodes._helpers import _as_stack, _configuration_result, _fail_if_log, _seq_dep
from oxdna.part1_md import check_md, prepare_md
from oxdna.util.execution import QcFailed, finish_qc, read_qc, run_oxdna
from oxdna.util.system_dict import materialize_production


@node
async def production_md(production: OxdnaProduction, fusion: OxdnaConfigurationResult, **kwargs):
    """
    I.3 Production MD without traps, then the completion and pair checks.

    SimstackResult:
        result (OxdnaConfigurationResult): Production start configuration and the run folder.
    """
    node_runner = kwargs.get("node_runner")
    work = Path.cwd() / "production_md"
    try:
        spec = materialize_production(production, work / "inputs")
        fused = await _as_stack(fusion.configuration)
        fused_path = fused.get(local_dir=work / "fused")
        out = work / "md"
        prepare_md.main(spec, fused_path, out)
        prepare_qc = read_qc(out)
        if spec["stop_on_qc_fail"] and prepare_qc.get("status") == "fail":
            return node_runner.fail("; ".join(prepare_qc.get("problems") or ["prepare_md failed"]))
        code = run_oxdna(out)
        if code != 0:
            return node_runner.fail(f"oxDNA exited {code}")
        failed = _fail_if_log(out, _seq_dep(spec, out).name, node_runner)
        if failed is not None:
            return failed
        check_md.main(spec, out)
        qc = finish_qc(out, _seq_dep(spec, out), spec["stop_on_qc_fail"])
        return await _configuration_result(spec["name"], out, qc, out / "start.dat")
    except QcFailed as exc:
        return node_runner.fail(str(exc))
    except Exception as exc:
        node_runner.error(str(exc))
        return node_runner.fail(str(exc))