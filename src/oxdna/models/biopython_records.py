"""Referenced structure hierarchy and ordered alternate conformations.

Each residue document represents one chain position. A disordered residue has
multiple variants and a selected residue name; a disordered atom has multiple
alternatives and a selected altloc. Lists preserve Biopython child order.
"""

from math import isfinite

from odmantic import EmbeddedModel, Field, Model, Reference
from pydantic import field_validator, model_validator
from simstack.models import simstack_model


def _nonempty(value):
    if not value:
        raise ValueError("identifier must not be empty")
    return value


@simstack_model
class AtomRecord(EmbeddedModel):
    field_name: str = "AtomRecord"
    name: str
    full_name: str
    coordinates: list[float]
    serial_number: int | None = None
    element: str | None = None
    occupancy: float | None = None
    bfactor: float | None = None
    altloc: str = " "
    anisou: list[float] | None = None
    sigatm: list[float] | None = None
    siguij: list[float] | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value):
        return _nonempty(value)

    @field_validator("altloc")
    @classmethod
    def validate_altloc(cls, value):
        if len(value) != 1:
            raise ValueError("altloc must be one character")
        return value

    @field_validator("coordinates", "anisou", "sigatm", "siguij")
    @classmethod
    def validate_vectors(cls, value, info):
        lengths = {"coordinates": 3, "anisou": 6, "sigatm": 5, "siguij": 6}
        if value is not None and (len(value) != lengths[info.field_name] or not all(isfinite(x) for x in value)):
            raise ValueError(f"{info.field_name} must contain {lengths[info.field_name]} finite numbers")
        return value

    @field_validator("occupancy", "bfactor")
    @classmethod
    def validate_finite(cls, value):
        if value is not None and not isfinite(value):
            raise ValueError("atom metadata must be finite")
        return value


@simstack_model
class AtomGroup(EmbeddedModel):
    """One ordinary atom or an ordered disordered-atom wrapper."""

    field_name: str = "AtomGroup"
    disordered: bool = False
    alternatives: list[AtomRecord]
    selected_altloc: str | None = None

    @model_validator(mode="after")
    def validate_alternatives(self):
        if not self.alternatives:
            raise ValueError("atom group must have alternatives")
        names = {atom.name for atom in self.alternatives}
        altlocs = [atom.altloc for atom in self.alternatives]
        if len(names) != 1 or len(set(altlocs)) != len(altlocs):
            raise ValueError("atom alternatives must share a name and have unique altlocs")
        if self.disordered:
            if self.selected_altloc not in altlocs:
                raise ValueError("selected atom alternative is missing")
        elif len(altlocs) != 1 or self.selected_altloc is not None:
            raise ValueError("ordinary atom must have one alternative and no selection")
        return self


@simstack_model
class ResidueVariant(EmbeddedModel):
    field_name: str = "ResidueVariant"
    residue_name: str
    segment_id: str
    atoms: list[AtomGroup] = Field(default_factory=list)

    @field_validator("residue_name")
    @classmethod
    def validate_name(cls, value):
        return _nonempty(value)

    @model_validator(mode="after")
    def validate_atoms(self):
        names = [group.alternatives[0].name for group in self.atoms]
        if len(names) != len(set(names)):
            raise ValueError("duplicate atom names")
        return self


@simstack_model
class StructureRecord(Model):
    field_name: str = "StructureRecord"
    structure_id: str
    model_count: int = Field(ge=0)

    @field_validator("structure_id")
    @classmethod
    def validate_id(cls, value):
        return _nonempty(value)


@simstack_model
class ModelRecord(Model):
    field_name: str = "ModelRecord"
    structure: StructureRecord = Reference()
    model_id: int
    serial_number: int | None = None
    position: int
    chain_count: int = Field(ge=0)

    @field_validator("position")
    @classmethod
    def validate_position(cls, value):
        if value < 0:
            raise ValueError("position must be nonnegative")
        return value


@simstack_model
class ChainRecord(Model):
    field_name: str = "ChainRecord"
    model: ModelRecord = Reference()
    chain_id: str
    position: int
    residue_count: int = Field(ge=0)

    @field_validator("chain_id")
    @classmethod
    def validate_id(cls, value):
        return _nonempty(value)

    @field_validator("position")
    @classmethod
    def validate_position(cls, value):
        if value < 0:
            raise ValueError("position must be nonnegative")
        return value


@simstack_model
class ResidueRecord(Model):
    field_name: str = "ResidueRecord"
    chain: ChainRecord = Reference()
    hetero_flag: str
    sequence_number: int
    insertion_code: str
    position: int
    disordered: bool = False
    variants: list[ResidueVariant]
    selected_residue_name: str | None = None

    @field_validator("hetero_flag")
    @classmethod
    def validate_hetero_flag(cls, value):
        return _nonempty(value)

    @field_validator("insertion_code")
    @classmethod
    def validate_insertion_code(cls, value):
        if len(value) != 1:
            raise ValueError("insertion code must be one character")
        return value

    @field_validator("position")
    @classmethod
    def validate_position(cls, value):
        if value < 0:
            raise ValueError("position must be nonnegative")
        return value

    @model_validator(mode="after")
    def validate_variants(self):
        names = [variant.residue_name for variant in self.variants]
        if not names or len(names) != len(set(names)):
            raise ValueError("residue variants must have unique names")
        if self.disordered:
            if self.selected_residue_name not in names:
                raise ValueError("selected residue variant is missing")
        elif len(names) != 1 or self.selected_residue_name is not None:
            raise ValueError("ordinary residue must have one variant and no selection")
        return self