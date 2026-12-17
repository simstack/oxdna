from pathlib import Path

from simstack.core.context import context
from simstack.models import FileStack

from oxdna.models.system import OxdnaConfigurationResult, OxdnaFolderResult
from oxdna.util.archive import pack_directory
from oxdna.util.execution import log_problems, parse_weight_overrides


async def _saved(path):
    stack = FileStack.from_local_file(path, in_memory=True)
    await context.db.save(stack)
    return stack


async def _as_stack(value):
    if isinstance(value, FileStack):
        return value
    found = await context.db.find_one(FileStack, FileStack.id == value)
    if found is None:
        raise ValueError(f"FileStack {value} was not found")
    return found


async def _configuration_result(name, folder, qc, configuration):
    folder_file = pack_directory(folder)
    await context.db.save(folder_file)
    configuration_file = await _saved(configuration)
    return OxdnaConfigurationResult(
        system_name=name,
        step=str(qc.get("step", "")),
        qc_status=str(qc["status"]),
        problems=[str(item) for item in (qc.get("problems") or [])],
        warnings=[str(item) for item in (qc.get("warnings") or [])],
        oxdna_version=str(qc["oxdna_version"]),
        seq_dep_sha256=str(qc["seq_dep_sha256"]),
        folder=folder_file,
        configuration=configuration_file,
    )


async def _folder_result(name, folder, qc):
    folder_file = pack_directory(folder)
    await context.db.save(folder_file)
    return OxdnaFolderResult(
        system_name=name,
        step=str(qc.get("step", "")),
        qc_status=str(qc["status"]),
        problems=[str(item) for item in (qc.get("problems") or [])],
        warnings=[str(item) for item in (qc.get("warnings") or [])],
        oxdna_version=str(qc["oxdna_version"]),
        seq_dep_sha256=str(qc["seq_dep_sha256"]),
        folder=folder_file,
    )


def _seq_dep(system, folder):
    return folder / Path(system["oxdna"]["seq_dep_file"]).name


async def _weight_overrides(model, work):
    if not model.use_weight_overrides:
        return None
    stack = await _as_stack(model.weight_overrides)
    path = stack.get(local_dir=work / "overrides")
    return parse_weight_overrides(path)


def _fail_if_log(folder, seq_dep_name, node_runner):
    problems = log_problems(folder / "oxdna.log", seq_dep_name)
    if problems:
        return node_runner.fail("; ".join(problems))
    return None