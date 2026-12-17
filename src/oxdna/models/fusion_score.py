from odmantic import Field, Model, Reference
from pydantic import field_validator, model_validator
from simstack.models import FileStack, simstack_model
from simstack.models.simple_table import SimpleTable

from .system import OxdnaBackend, OxdnaConfigurationResult


@simstack_model
class OxdnaFusionScoreSettings(Model):
    field_name: str = "OxdnaFusionScoreSettings"
    name: str
    salt_M: float = Field(gt=0)
    temperature_C: float
    md_backend: OxdnaBackend
    fusion_steps: int = Field(gt=0)
    trap_stiffness: float = Field(gt=0)
    trap_r0: float = Field(ge=0)
    print_conf_interval: int = Field(gt=0)
    discard_fraction: float = Field(ge=0, lt=1)
    stop_on_qc_fail: bool = True


@simstack_model
class OxdnaFusionScoreXInput(Model):
    field_name: str = "OxdnaFusionScoreXInput"
    topology: FileStack = Reference()
    configuration: FileStack = Reference()
    partner_a_strands: list[int] = Field(default_factory=lambda: [1, 2, 3], min_length=1)
    partner_b_strands: list[int] = Field(default_factory=lambda: [4, 5], min_length=1)
    sticky_strand_a: int = 3
    sticky_strand_b: int = 4
    sticky_sequence_a: str = Field("CGATTGACTCTC", min_length=1)
    sticky_sequence_b: str = Field("GAGAGT", min_length=1)

    @field_validator("sticky_sequence_a", "sticky_sequence_b")
    @classmethod
    def validate_sticky_sequence(cls, value):
        value = value.upper()
        if any(base not in "ACGT" for base in value):
            raise ValueError("sticky sequences must contain only A, C, G, or T")
        return value

    @model_validator(mode="after")
    def validate_partner_assignments(self):
        strands_a = self.partner_a_strands
        strands_b = self.partner_b_strands
        if len(set(strands_a)) != len(strands_a) or len(set(strands_b)) != len(strands_b):
            raise ValueError("partner strand assignments cannot contain duplicates")
        if set(strands_a) & set(strands_b):
            raise ValueError("partner strand assignments must be disjoint")
        if not strands_a or not strands_b:
            raise ValueError("both partners must contain at least one strand")
        if self.sticky_strand_a != strands_a[-1] or self.sticky_strand_b != strands_b[0]:
            raise ValueError("the sticky strands must be the last A strand and first B strand")
        return self


@simstack_model
class OxdnaFusionScoreSystem(Model):
    field_name: str = "OxdnaFusionScoreSystem"
    name: str
    topology: FileStack = Reference()
    configuration: FileStack = Reference()
    seq_dep_file: FileStack = Reference()
    overlap_pairs: list[list[int]]
    box_size: float = Field(gt=0)
    partner_a_strands: list[int] = Field(default_factory=list)
    partner_b_strands: list[int] = Field(default_factory=list)
    sticky_strand_a: int | None = None
    sticky_strand_b: int | None = None
    sticky_length_a: int | None = None
    sticky_length_b: int | None = None
    duplex_a_ids: list[int] = Field(default_factory=list)
    duplex_b_ids: list[int] = Field(default_factory=list)
    duplex_a_3end: int | None = None
    duplex_b_3end: int | None = None


@simstack_model
class OxdnaFusionScoreResult(Model):
    field_name: str = "OxdnaFusionScoreResult"
    system_name: str
    md: OxdnaConfigurationResult = Reference()
    summary: SimpleTable = Reference()
    folder: FileStack = Reference()