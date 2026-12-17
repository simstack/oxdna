import math
from typing import Literal, Optional

from odmantic import Field, Model, Reference
from pydantic import field_validator, model_validator
from simstack.models import FileStack, simstack_model
from simstack.models.file_list import FileListModel
from simstack.util.cleaned_json_schema import cleaned_json_schema
from simstack.util.generate_ui_schema import generate_ui_schema


def _sync_optional_files(data, toggles):
    if not isinstance(data, dict):
        return data
    for toggle, filename in toggles.items():
        if toggle not in data:
            data[toggle] = data.get(filename) is not None
        if data.get(toggle):
            if data.get(filename) is None:
                raise ValueError(f"{filename} is required when {toggle} is enabled")
        else:
            data[filename] = None
    return data


def _optional_files_json_schema(cls, toggles):
    schema = cleaned_json_schema(cls)
    schema["title"] = cls.__name__
    properties = schema["properties"]
    for toggle, filename in toggles.items():
        file_schema = properties.pop(filename, None)
        schema.setdefault("dependencies", {})[toggle] = {
            "oneOf": [
                {"properties": {toggle: {"const": False}}},
                {
                    "properties": {
                        toggle: {"const": True},
                        filename: file_schema,
                    },
                    "required": [filename],
                },
            ]
        }
    return schema


def _optional_files_ui_schema(cls, toggles):
    ui = generate_ui_schema(cls)
    ui["field_name"] = {"ui:widget": "hidden"}
    for toggle, filename in toggles.items():
        title = "Use " + filename.replace("_", " ")
        ui[toggle] = {"ui:widget": "checkbox", "ui:title": title}
        ui.setdefault(filename, {})["ui:condition"] = {toggle: True}
    return ui


@simstack_model
class TacoConversionResult(Model):
    field_name: str = "TacoConversionResult"
    converter: str
    files: FileListModel = Reference()


@simstack_model
class XYZToOxdnaInput(Model):
    field_name: str = "XYZToOxdnaInput"
    centerline: FileStack = Reference()
    closed: bool = True
    double_stranded: bool = True
    nicked: bool = False
    supercoiling_density: float = Field(0.0)
    writhe: float = Field(0.0)
    seed: Optional[int] = Field(None, ge=0)
    use_sequence: bool = False
    sequence: Optional[FileStack] = None

    @model_validator(mode="after")
    def validate_strand_options(self):
        if self.nicked and not self.double_stranded:
            raise ValueError("nicked is only valid for double-stranded DNA")
        return self

    @field_validator("supercoiling_density", "writhe")
    @classmethod
    def validate_finite_settings(cls, value):
        if not math.isfinite(value):
            raise ValueError("value must be finite")
        return value

    @model_validator(mode="before")
    @classmethod
    def sync_optional_fields(cls, data):
        return _sync_optional_files(data, {"use_sequence": "sequence"})

    @classmethod
    def json_schema(cls, recursive=True):
        return _optional_files_json_schema(cls, {"use_sequence": "sequence"})

    @classmethod
    def ui_schema(cls):
        return _optional_files_ui_schema(cls, {"use_sequence": "sequence"})


@simstack_model
class OxdnaToLammpsInput(Model):
    field_name: str = "OxdnaToLammpsInput"
    topology: FileStack = Reference()
    configuration: FileStack = Reference()


@simstack_model
class LammpsToOxdnaInput(Model):
    field_name: str = "LammpsToOxdnaInput"
    data_file: FileStack = Reference()
    use_trajectory: bool = False
    trajectory: Optional[FileStack] = None

    @model_validator(mode="before")
    @classmethod
    def sync_optional_fields(cls, data):
        return _sync_optional_files(data, {"use_trajectory": "trajectory"})

    @classmethod
    def json_schema(cls, recursive=True):
        return _optional_files_json_schema(cls, {"use_trajectory": "trajectory"})

    @classmethod
    def ui_schema(cls):
        return _optional_files_ui_schema(cls, {"use_trajectory": "trajectory"})


@simstack_model
class OxdnaToPdbInput(Model):
    field_name: str = "OxdnaToPdbInput"
    topology: FileStack = Reference()
    configuration: FileStack = Reference()
    direction: Literal["35", "53"] = "53"
    hydrogens: bool = True
    uniform_residue_names: bool = False
    one_file_per_strand: bool = False
    use_rmsf_file: bool = False
    rmsf_file: Optional[FileStack] = None

    @model_validator(mode="before")
    @classmethod
    def sync_optional_fields(cls, data):
        return _sync_optional_files(data, {"use_rmsf_file": "rmsf_file"})

    @classmethod
    def json_schema(cls, recursive=True):
        return _optional_files_json_schema(cls, {"use_rmsf_file": "rmsf_file"})

    @classmethod
    def ui_schema(cls):
        return _optional_files_ui_schema(cls, {"use_rmsf_file": "rmsf_file"})


@simstack_model
class PdbToOxdnaInput(Model):
    field_name: str = "PdbToOxdnaInput"
    pdb: FileStack = Reference()
    direction: Literal["35", "53"] = "53"
    models_as_strands: bool = False


@simstack_model
class CadnanoToOxdnaInput(Model):
    field_name: str = "CadnanoToOxdnaInput"
    design: FileStack = Reference()
    lattice: Literal["sq", "he"]
    seed: Optional[int] = Field(None, ge=0)
    box: Optional[float] = Field(None, gt=0)
    use_sequence: bool = False
    sequence: Optional[FileStack] = None
    print_virt2nuc: bool = False
    print_oxview: bool = False

    @model_validator(mode="before")
    @classmethod
    def sync_optional_fields(cls, data):
        return _sync_optional_files(data, {"use_sequence": "sequence"})

    @classmethod
    def json_schema(cls, recursive=True):
        return _optional_files_json_schema(cls, {"use_sequence": "sequence"})

    @classmethod
    def ui_schema(cls):
        return _optional_files_ui_schema(cls, {"use_sequence": "sequence"})

    @field_validator("box")
    @classmethod
    def validate_finite_box(cls, value):
        if value is not None and not math.isfinite(value):
            raise ValueError("box must be finite")
        return value


@simstack_model
class CandoToOxdnaInput(Model):
    field_name: str = "CandoToOxdnaInput"
    cando: FileStack = Reference()
    box: float = Field(100.0, gt=0)
    print_force_file: bool = False

    @field_validator("box")
    @classmethod
    def validate_finite_box(cls, value):
        if not math.isfinite(value):
            raise ValueError("box must be finite")
        return value


@simstack_model
class TiamatToOxdnaInput(Model):
    field_name: str = "TiamatToOxdnaInput"
    tiamat: FileStack = Reference()
    molecule: Literal["DNA", "RNA"] = "DNA"
    tiamat_version: Literal[1, 2] = 2
    default_base: str | int = "R"
    print_force_file: bool = False
    print_oxview: bool = False

    @field_validator("default_base")
    @classmethod
    def validate_default_base(cls, value):
        if isinstance(value, int):
            return value
        value = value.upper()
        if value not in {"A", "C", "G", "T", "R"}:
            try:
                return int(value)
            except ValueError as exc:
                raise ValueError("default_base must be A, C, G, T, R, or an integer") from exc
        return value


@simstack_model
class VhelixToOxdnaInput(Model):
    field_name: str = "VhelixToOxdnaInput"
    vhelix: FileStack = Reference()
    box: float = Field(100.0, gt=0)
    seed: Optional[int] = Field(None, ge=0)

    @field_validator("box")
    @classmethod
    def validate_finite_box(cls, value):
        if not math.isfinite(value):
            raise ValueError("box must be finite")
        return value


@simstack_model
class RpolyToOxdnaInput(Model):
    field_name: str = "RpolyToOxdnaInput"
    rpoly: FileStack = Reference()
    seed: Optional[int] = Field(None, ge=0)
    print_oxview: bool = False


@simstack_model
class ScadnanoToOxdnaInput(Model):
    field_name: str = "ScadnanoToOxdnaInput"
    design: FileStack = Reference()