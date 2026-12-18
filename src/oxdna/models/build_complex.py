from math import isfinite

from odmantic import Field, Model, Reference
from pydantic import field_validator
from simstack.models import FileStack, simstack_model

from .system import OxdnaBackend


@simstack_model
class BuildComplexSettings(Model):
    """Sequence-alignment and staged MD settings for building a DNA complex."""

    field_name: str = "BuildComplexSettings"
    name: str = "sequence_complex"
    salt_M: float = Field(0.5, gt=0)
    start_temperature_C: float = Field(60.0, gt=-273.15)
    end_temperature_C: float = Field(25.0, gt=-273.15)
    annealing_stages: int = Field(8, ge=2)
    steps_per_stage: int = Field(100_000, gt=0)
    md_backend: OxdnaBackend = OxdnaBackend.CPU
    trap_stiffness: float = Field(0.2, gt=0)
    trap_r0: float = Field(1.2, ge=0)
    print_conf_interval: int = Field(1_000, gt=0)

    @field_validator("start_temperature_C", "end_temperature_C")
    @classmethod
    def validate_temperature(cls, value):
        if not isfinite(value) or value <= -273.15:
            raise ValueError("annealing temperatures must be finite and above absolute zero")
        return value


@simstack_model
class BuildComplexResult(Model):
    field_name: str = "BuildComplexResult"
    system_name: str
    selected_pair_count: int = Field(ge=0)
    realized_pair_count: int = Field(ge=0)
    temperatures_C: list[float]
    strand_pairs: list[list[int]]
    configuration: FileStack = Reference()
    folder: FileStack = Reference()