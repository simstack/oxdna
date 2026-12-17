from enum import Enum
from typing import Optional

from odmantic import EmbeddedModel, Model, Reference
from pydantic import model_validator
from simstack.models import FileStack, simstack_model
from simstack.util.cleaned_json_schema import cleaned_json_schema
from simstack.util.generate_ui_schema import generate_ui_schema


class OxdnaBackend(str, Enum):
    CPU = "CPU"
    CUDA = "CUDA"


@simstack_model
class OxdnaPartner(EmbeddedModel):
    field_name: str = "OxdnaPartner"
    strands: list[int]
    sticky_strand: int
    other_sticky_strands: list[int]
    sticky_sequence: str


@simstack_model
class OxdnaUmbrellaWeights(EmbeddedModel):
    field_name: str = "OxdnaUmbrellaWeights"
    unbound_far: float
    unbound_near: float
    bound: list[float]


def require_weight_overrides(data):
    if not isinstance(data, dict):
        return data
    if "use_weight_overrides" not in data:
        raise ValueError("use_weight_overrides is required")
    if data.get("use_weight_overrides"):
        if data.get("weight_overrides") is None:
            raise ValueError("weight_overrides is required when use_weight_overrides is true")
    else:
        data["weight_overrides"] = None
    return data


def weight_override_json_schema(cls):
    schema = cleaned_json_schema(cls)
    schema["title"] = cls.__name__
    props = schema["properties"]
    overrides = props.pop("weight_overrides", None)
    schema.setdefault("dependencies", {})["use_weight_overrides"] = {
        "oneOf": [
            {"properties": {"use_weight_overrides": {"const": False}}},
            {
                "properties": {
                    "use_weight_overrides": {"const": True},
                    "weight_overrides": overrides,
                }
            },
        ]
    }
    return schema


def weight_override_ui_schema(cls):
    ui = generate_ui_schema(cls)
    ui["field_name"] = {"ui:widget": "hidden"}
    ui["use_weight_overrides"] = {
        "ui:widget": "checkbox",
        "ui:title": "Use an accepted weights file",
    }
    ui.setdefault("weight_overrides", {})["ui:condition"] = {"use_weight_overrides": True}
    return ui


@simstack_model
class OxdnaFusion(Model):
    """I.2 Mutual-trap fusion. No production or umbrella fields.
        File in order: toplogy, configuration, sequence-dep file
    """

    field_name: str = "OxdnaFusion"
    topology: FileStack = Reference()
    configuration: FileStack = Reference()
    seq_dep_file: FileStack = Reference()
    seq_dep_key: str
    strands_a: list[int]
    strands_b: list[int]
    salt_M: float
    md_backend: OxdnaBackend
    fusion_temperature_C: float
    fusion_steps: int
    trap_stiffness: float
    trap_r0: float
    print_conf_interval: int
    stop_on_qc_fail: bool


@simstack_model
class OxdnaProduction(Model):
    """I.3 Production MD. The starting configuration is the fusion result."""

    field_name: str = "OxdnaProduction"
    name: str
    topology: FileStack = Reference()
    seq_dep_file: FileStack = Reference()
    seq_dep_key: str
    partner_a: OxdnaPartner
    partner_b: OxdnaPartner
    salt_M: float
    temperature_C: float
    md_backend: OxdnaBackend
    box: float
    equilibration_steps: int
    steps: int
    print_conf_interval: int
    print_every: int
    discard_fraction: float
    stop_on_qc_fail: bool


@simstack_model
class OxdnaPairEnergies(Model):
    """I.4 Pair energies. Topology and trajectory come from the production folder."""

    field_name: str = "OxdnaPairEnergies"
    name: str
    seq_dep_file: FileStack = Reference()
    seq_dep_key: str
    partner_a: OxdnaPartner
    partner_b: OxdnaPartner
    salt_M: float
    temperature_C: float
    discard_fraction: float
    stop_on_qc_fail: bool


@simstack_model
class OxdnaFragment(Model):
    """II.1 Fragment cut and the first umbrella-round inputs."""

    field_name: str = "OxdnaFragment"
    name: str
    topology: FileStack = Reference()
    seq_dep_file: FileStack = Reference()
    seq_dep_key: str
    partner_a: OxdnaPartner
    partner_b: OxdnaPartner
    salt_M: float
    temperature_C: float
    duplex_bp_a: int
    duplex_bp_b: int
    box: float
    contact_distance: float
    initial_weights: OxdnaUmbrellaWeights
    seed: int
    round_steps: int
    round_replicas: int
    round_equilibration_steps: int
    print_every: int
    extrapolate_from_C: float
    extrapolate_to_C: float
    extrapolate_step_C: float
    stop_on_qc_fail: bool


@simstack_model
class OxdnaUmbrellaRound(Model):
    """II.2 One VMMC round. The oxDNA input is already in the fragment folder."""

    field_name: str = "OxdnaUmbrellaRound"
    name: str
    seq_dep_file: FileStack = Reference()
    stop_on_qc_fail: bool


@simstack_model
class OxdnaWeightUpdate(Model):
    """II.2 Weight update from a finished round."""

    field_name: str = "OxdnaWeightUpdate"
    name: str
    seq_dep_file: FileStack = Reference()
    stop_on_qc_fail: bool
    weight_cap: float
    min_transitions: int
    use_weight_overrides: bool
    weight_overrides: Optional[FileStack] = None

    @model_validator(mode="before")
    @classmethod
    def sync_weight_overrides(cls, data):
        return require_weight_overrides(data)

    @classmethod
    def json_schema(cls, recursive=True):
        return weight_override_json_schema(cls)

    @classmethod
    def ui_schema(cls):
        return weight_override_ui_schema(cls)


@simstack_model
class OxdnaUmbrellaTune(Model):
    """II.2 Repeat a round and a weight update until convergence or max_rounds."""

    field_name: str = "OxdnaUmbrellaTune"
    name: str
    seq_dep_file: FileStack = Reference()
    stop_on_qc_fail: bool
    weight_cap: float
    min_transitions: int
    max_rounds: int
    use_weight_overrides: bool
    weight_overrides: Optional[FileStack] = None

    @model_validator(mode="before")
    @classmethod
    def sync_weight_overrides(cls, data):
        return require_weight_overrides(data)

    @classmethod
    def json_schema(cls, recursive=True):
        return weight_override_json_schema(cls)

    @classmethod
    def ui_schema(cls):
        return weight_override_ui_schema(cls)


@simstack_model
class OxdnaUmbrellaProduction(Model):
    """II.3 Production VMMC. Weights and the fragment come from the tuning folder."""

    field_name: str = "OxdnaUmbrellaProduction"
    name: str
    seq_dep_file: FileStack = Reference()
    seq_dep_key: str
    salt_M: float
    temperature_C: float
    seed: int
    production_steps: int
    production_replicas: int
    round_equilibration_steps: int
    print_every: int
    extrapolate_from_C: float
    extrapolate_to_C: float
    extrapolate_step_C: float
    stop_on_qc_fail: bool


@simstack_model
class OxdnaUmbrellaAnalysis(Model):
    """II.4 Bound fractions and melting temperatures from the production histograms."""

    field_name: str = "OxdnaUmbrellaAnalysis"
    name: str
    seq_dep_file: FileStack = Reference()
    stop_on_qc_fail: bool
    temperature_C: float
    salt_M: float
    concentration_M: float
    box: float
    target_fractions: list[float]
    far_from_simulation_C: float


@simstack_model
class OxdnaConfigurationResult(Model):
    field_name: str = "OxdnaConfigurationResult"
    system_name: str
    step: str
    qc_status: str
    problems: list[str]
    warnings: list[str]
    oxdna_version: str
    seq_dep_sha256: str
    folder: FileStack = Reference()
    configuration: FileStack = Reference()


@simstack_model
class OxdnaFolderResult(Model):
    field_name: str = "OxdnaFolderResult"
    system_name: str
    step: str
    qc_status: str
    problems: list[str]
    warnings: list[str]
    oxdna_version: str
    seq_dep_sha256: str
    folder: FileStack = Reference()


@simstack_model
class OxdnaPdbInput(Model):
    """Inputs for converting an atomistic DNA PDB to oxDNA.

    Attributes:
        field_name: Simstack model identifier.
        pdb: PDB file containing the atomistic DNA structure.
        direction: Residue order in the PDB: "35" for 3' to 5', or "53"
            for 5' to 3'.
        models_as_strands: Treat PDB models as separate strands when true;
            otherwise convert only the first model. Defaults to false.
    """

    field_name: str = "OxdnaPdbInput"
    pdb: FileStack = Reference()
    direction: str
    models_as_strands: bool = False


@simstack_model
class OxdnaData(Model):
    """oxDNA topology and configuration with optional sequence parameters."""

    field_name: str = "OxdnaData"
    topology: FileStack = Reference()
    configuration: FileStack = Reference()
    seq_dep_file: Optional[FileStack] = None

    @classmethod
    def ui_schema(cls):
        ui_schema = generate_ui_schema(cls)
        ui_schema["ui:field"] = "OxdnaField"
        return ui_schema
