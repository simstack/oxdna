from pathlib import Path

from simstack.core.node import node

from oxdna.models.system import OxdnaConfigurationResult, OxdnaFragment
from oxdna.nodes._helpers import _as_stack, _folder_result
from oxdna.part2_umbrella import prepare_fragment
from oxdna.util.execution import QcFailed, finish_qc
from oxdna.util.system_dict import materialize_fragment


@node
async def fragment(fragment_input: OxdnaFragment, fusion: OxdnaConfigurationResult, **kwargs):
    """
    II.1 Cut the sticky-end fragment, separate the partners, and write initial weights.

    SimstackResult:
        result (OxdnaFolderResult): Round folder with one run_* directory per replica.
    """
    node_runner = kwargs.get("node_runner")
    work = Path.cwd() / "fragment"
    try:
        spec = materialize_fragment(fragment_input, work / "inputs")
        fused = await _as_stack(fusion.configuration)
        fused_path = fused.get(local_dir=work / "fused")
        out = work / "rounds"
        prepare_fragment.main(spec, fused_path, out)
        qc = finish_qc(out, spec["_dir"] / spec["oxdna"]["seq_dep_file"], spec["stop_on_qc_fail"])
        return await _folder_result(spec["name"], out, qc)
    except QcFailed as exc:
        return node_runner.fail(str(exc))
    except Exception as exc:
        node_runner.error(str(exc))
        return node_runner.fail(str(exc))