from pathlib import Path

from simstack.core.node import node

from oxdna.models.system import OxdnaFusion
from oxdna.nodes._helpers import _configuration_result, _fail_if_log, _seq_dep
from oxdna.part1_md import prepare_fusion
from oxdna.util.execution import QcFailed, finish_qc, run_oxdna
from oxdna.util.system_dict import materialize_fusion


@node
async def fuse(fusion: OxdnaFusion, **kwargs):
    """
    I.2 Fusion MD. Mutual traps pull the designed sticky-end pairs together.

    SimstackResult:
        result (OxdnaConfigurationResult): Fused configuration and the run folder.
    """
    node_runner = kwargs.get("node_runner")
    work = Path.cwd() / "fuse"
    try:
        spec = materialize_fusion(fusion, work / "inputs", kwargs.get("custom_name"))
        out = work / "fusion"
        prepare_fusion.main(spec, out)
        code = run_oxdna(out)
        if code != 0:
            return node_runner.fail(f"oxDNA exited {code}")
        failed = _fail_if_log(out, _seq_dep(spec, out).name, node_runner)
        if failed is not None:
            return failed
        if not (out / "last_conf.dat").is_file():
            return node_runner.fail("last_conf.dat was not written")
        qc = finish_qc(out, _seq_dep(spec, out), spec["stop_on_qc_fail"])
        return await _configuration_result(spec["name"], out, qc, out / "last_conf.dat")
    except QcFailed as exc:
        return node_runner.fail(str(exc))
    except Exception as exc:
        node_runner.error(str(exc))
        return node_runner.fail(str(exc))