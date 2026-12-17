import shutil
import subprocess
import sys
import tempfile
from collections.abc import Awaitable, Callable, Iterable, Mapping
from pathlib import Path
from typing import Optional

from simstack.core.context import context
from simstack.models import FileStack
from simstack.models.file_list import FileListModel

from taxcoxDNA.models.converters import TacoConversionResult


TACOXDNA_UPSTREAM_REVISION = "d1a7488ecf07478a86248c99db9906c5ddef4721"
TACOXDNA_ROOT = Path(__file__).resolve().parent / "tacoxDNA"


async def _as_stack(value):
    if isinstance(value, FileStack):
        return value
    stack = await context.db.find_one(FileStack, FileStack.id == value)
    if stack is None:
        raise ValueError(f"FileStack {value} was not found")
    return stack


def _safe_filename(name, fallback):
    safe_name = Path(str(name or fallback).replace("\\", "/")).name
    if not safe_name or safe_name in {".", ".."}:
        return fallback
    return safe_name


async def _stage_input(value, work, role, fallback_name):
    stack = await _as_stack(value)
    filename = _safe_filename(stack.name, fallback_name)
    staged = work / f"{role}_{filename}"
    upload_dir = work / ".uploads" / role
    upload_dir.mkdir(parents=True, exist_ok=True)
    source = Path(stack.get(local_dir=upload_dir))
    if not source.is_file():
        raise ValueError(f"Uploaded input for {role} is not a file")
    shutil.copyfile(source, staged)
    return staged


def build_command(script_name: str, arguments: Iterable[str]) -> list[str]:
    script = TACOXDNA_ROOT / "src" / script_name
    if not script.is_file():
        raise FileNotFoundError(f"tacoxDNA converter not found: {script}")
    return [sys.executable, str(script), *(str(argument) for argument in arguments)]


async def run_conversion(
    *,
    converter: str,
    script_name: str,
    file_inputs: Mapping[str, tuple[Optional[FileStack], str]],
    build_arguments: Callable[[dict[str, Path]], Iterable[str]],
    required_outputs: Callable[[dict[str, Path], Path], Iterable[Path]],
    optional_outputs: Callable[[dict[str, Path], Path], Iterable[Path]] = lambda _inputs, _work: (),
    output_globs: Callable[[dict[str, Path], Path], Iterable[str]] = lambda _inputs, _work: (),
    required_globs: Callable[[dict[str, Path], Path], Iterable[str]] = lambda _inputs, _work: (),
    process_outputs: Callable[[list[Path]], Awaitable[None]] | None = None,
    return_node_runner: bool = False,
    node_runner,
) -> TacoConversionResult | object:
    try:
        with tempfile.TemporaryDirectory(prefix="tacoxdna_") as temporary:
            work = Path(temporary)
            staged_inputs = {}
            for role, (value, fallback_name) in file_inputs.items():
                if value is not None:
                    staged_inputs[role] = await _stage_input(value, work, role, fallback_name)

            command = build_command(script_name, build_arguments(staged_inputs))
            result = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=3600)
            if result.returncode:
                message = result.stderr.strip() or result.stdout.strip() or str(result.returncode)
                raise ValueError(f"{converter} conversion failed: {message}")

            required = [Path(path) for path in required_outputs(staged_inputs, work)]
            optional = [Path(path) for path in optional_outputs(staged_inputs, work)]
            for pattern in required_globs(staged_inputs, work):
                matched = sorted(work.glob(pattern))
                if not matched:
                    raise ValueError(f"{converter} did not produce expected output matching {pattern}")
                required.extend(matched)
            for path in required:
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"{converter} did not produce a non-empty output file: {path.name}")

            outputs = list(dict.fromkeys(required))
            for path in optional:
                if path.is_file() and path.stat().st_size:
                    outputs.append(path)
            for pattern in output_globs(staged_inputs, work):
                outputs.extend(path for path in sorted(work.glob(pattern)) if path.is_file() and path.stat().st_size)
            if not outputs:
                raise ValueError(f"{converter} produced no output files")

            if process_outputs is not None:
                try:
                    await process_outputs(list(dict.fromkeys(outputs)))
                except Exception as exc:
                    node_runner.error(f"Could not create {converter} output preview: {exc}")

            stacks = []
            for path in dict.fromkeys(outputs):
                stack = FileStack.from_local_file(path, in_memory=True)
                await context.db.save(stack)
                stacks.append(stack)
            files = FileListModel(elements=stacks)
            await context.db.save(files)
            if result.stderr.strip():
                node_runner.info(result.stderr.strip())
            conversion_result = TacoConversionResult(converter=converter, files=files)
            if return_node_runner:
                node_runner.result = conversion_result
                node_runner.files.extend(stacks)
                return node_runner.succeed()
            return conversion_result
    except Exception as exc:
        node_runner.error(str(exc))
        return node_runner.fail(str(exc))