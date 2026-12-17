from pathlib import Path

from simstack.core.node import node

from oxdna.models.system import OxdnaFolderResult, OxdnaUmbrellaRound
from oxdna.nodes._helpers import _as_stack, _folder_result
from oxdna.util.archive import unpack_directory
from oxdna.util.execution import QcFailed, finish_qc, require_vmmc_version, run_oxdna_replicas
from oxdna.util.oxdna_io import write_json
from oxdna.util.system_dict import file_name


@node
async def umbrella_round(round_input: OxdnaUmbrellaRound, fragment_result: OxdnaFolderResult, **kwargs):
    """
    II.2 One VMMC weight-tuning round for every run_* folder.

    SimstackResult:
        result (OxdnaFolderResult): The same round folder after oxDNA.
    """
    node_runner = kwargs.get("node_runner")
    work = Path.cwd() / "umbrella_round"
    try:
        require_vmmc_version()
        folder_stack = await _as_stack(fragment_result.folder)
        folder = unpack_directory(folder_stack, work / "unpacked")
        seq_name = file_name(round_input.seq_dep_file, "seq_dep_file")
        outcome = run_oxdna_replicas(folder, seq_name)
        if outcome["failures"]:
            detail = "; ".join(f"{item['run']}: {item['detail']}" for item in outcome["failures"])
            return node_runner.fail(detail)
        write_json(folder / "qc.json", {
            "step": "umbrella_round",
            "status": "ok",
            "problems": [],
            "warnings": [],
            "replicas": [item["run"] for item in outcome["results"]],
        })
        qc = finish_qc(folder, folder / "run_1" / seq_name, round_input.stop_on_qc_fail)
        return await _folder_result(round_input.name, folder, qc)
    except QcFailed as exc:
        return node_runner.fail(str(exc))
    except Exception as exc:
        node_runner.error(str(exc))
        return node_runner.fail(str(exc))