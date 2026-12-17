from pathlib import Path
import tomllib

import oxdna
from oxdna.models import system
from oxdna.nodes import workflow


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "oxdna"


def test_imports_resolve_from_src_package():
    assert Path(oxdna.__file__).resolve().parent == PACKAGE
    assert Path(system.__file__).resolve().is_relative_to(PACKAGE)
    assert Path(workflow.__file__).resolve().is_relative_to(PACKAGE)


def test_bundled_resources_remain_inside_package():
    assert (PACKAGE / "templates" / "input_fusion.txt").is_file()
    assert (PACKAGE / "templates" / "input_vmmc.txt").is_file()
    assert (PACKAGE / "data" / "example_YLs6" / "YLs6.top").is_file()
    assert (PACKAGE / "data" / "example_YLs6" / "YLs6.dat").is_file()
    assert (PACKAGE / "data" / "oxDNA2_sequence_dependent_parameters.txt").is_file()


def test_host_and_container_manifests_select_src_package():
    for manifest in ("pyproject.toml", "pyproject.docker"):
        config = tomllib.loads((ROOT / manifest).read_text(encoding="utf-8"))
        build = config["tool"]["hatch"]["build"]
        assert build["hooks"]["vcs"]["version-file"] == "src/oxdna/_version.py"
        assert build["targets"]["wheel"]["packages"] == ["src/oxdna", "src/taxcoxDNA"]
        assert "force-include" not in build["targets"]["wheel"]


def test_docker_context_excludes_nested_git_metadata():
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "**/.git" in dockerignore