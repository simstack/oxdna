from pathlib import Path

from simstack.core.node import node

from oxdna.models.system import OxdnaFolderResult, OxdnaUmbrellaAnalysis
from oxdna.nodes._helpers import _as_stack, _folder_result
from oxdna.part2_umbrella import analyse_umbrella
from oxdna.util.archive import unpack_directory
from oxdna.util.execution import QcFailed, finish_qc
from oxdna.util.oxdna_io import write_json
from oxdna.util.system_dict import materialize_umbrella_analysis


@node
async def umbrella_analysis(analysis: OxdnaUmbrellaAnalysis, production: OxdnaFolderResult, **kwargs):
    """
    II.4 Bound fractions, melting temperatures and the free-energy profile.

    SimstackResult:
        result (OxdnaFolderResult): Production folder including results.json.
    """
    node_runner = kwargs.get("node_runner")
    work = Path.cwd() / "umbrella_analysis"
    try:
        spec = materialize_umbrella_analysis(analysis, work / "inputs")
        folder_stack = await _as_stack(production.folder)
        folder = unpack_directory(folder_stack, work / "unpacked")
        analyse_umbrella.main(spec, folder)
        results = folder / "results.json"
        if not results.is_file():
            return node_runner.fail("results.json was not written")
        write_json(folder / "qc.json", {
            "step": "umbrella_analysis",
            "status": "ok",
            "problems": [],
            "warnings": [],
        })
        seq_name = spec["seq_dep_file"]
        qc = finish_qc(folder, folder / "run_1" / seq_name, spec["stop_on_qc_fail"])
        return await _folder_result(spec["name"], folder, qc)
    except QcFailed as exc:
        return node_runner.fail(str(exc))
    except Exception as exc:
        node_runner.error(str(exc))
        return node_runner.fail(str(exc))