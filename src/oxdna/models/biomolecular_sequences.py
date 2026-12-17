"""Independently persisted sequences and loss-aware Biopython conversion.

ObjectId primary keys identify documents; sequence_id retains biological labels.
Reserved annotations are represented by model fields, not by ``annotations``.
Nucleic records require DNA/RNA molecule_type and default missing topology to
linear. Protein records accept missing or protein molecule_type and no topology.
Features, per-letter annotations and database cross-references are unsupported.
"""

from copy import deepcopy
from math import isfinite
from typing import Any, Literal

from Bio.Seq import Seq, UndefinedSequenceError
from Bio.SeqRecord import SeqRecord
from odmantic import Field, Model, ObjectId
from pydantic import field_validator
from simstack.models import simstack_model


def _validate_json(value, active=None):
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and isfinite(value):
        return
    if type(value) not in (dict, list):
        raise ValueError("annotations must contain only strict JSON values")
    if active is None:
        active = set()
    if id(value) in active:
        raise ValueError("annotations must not contain circular JSON values")
    active.add(id(value))
    try:
        if type(value) is dict:
            if any(type(key) is not str for key in value):
                raise ValueError("JSON object keys must be strings")
            values = value.values()
        else:
            values = value
        for item in values:
            _validate_json(item, active)
    finally:
        active.remove(id(value))


def _annotations(value):
    if type(value) is not dict:
        raise ValueError("annotations must be a JSON object")
    _validate_json(value)
    if "molecule_type" in value or "topology" in value:
        raise ValueError("molecule_type and topology are reserved annotations")
    return deepcopy(value)


def _record_data(record):
    if record.features:
        raise ValueError("SeqRecord features are unsupported")
    if record.letter_annotations:
        raise ValueError("SeqRecord letter_annotations are unsupported")
    if record.dbxrefs:
        raise ValueError("SeqRecord dbxrefs are unsupported")
    try:
        if record.seq is None:
            raise ValueError("undefined sequence is unsupported")
        sequence = str(record.seq)
    except UndefinedSequenceError as exc:
        raise ValueError("undefined sequence is unsupported") from exc
    annotations = dict(record.annotations)
    _validate_json(annotations)
    return sequence, annotations


@simstack_model
class NucleicAcidStrand(Model):
    field_name: str = "NucleicAcidStrand"
    sequence_id: str
    sequence: str
    molecule_type: Literal["DNA", "RNA"]
    circular: bool = False
    description: str = ""
    annotations: dict[str, Any] = Field(default_factory=dict)

    @field_validator("annotations", mode="before")
    @classmethod
    def validate_annotations(cls, value):
        return _annotations(value)

    def to_seq(self):
        return Seq(self.sequence)

    def to_seqrecord(self):
        annotations = _annotations(self.annotations)
        annotations.update(molecule_type=self.molecule_type, topology="circular" if self.circular else "linear")
        return SeqRecord(self.to_seq(), id=self.sequence_id, name=self.sequence_id, description=self.description, annotations=annotations)

    @classmethod
    def from_seqrecord(cls, record):
        sequence, annotations = _record_data(record)
        molecule_type = annotations.pop("molecule_type", None)
        if molecule_type not in ("DNA", "RNA"):
            raise ValueError("molecule_type must be DNA or RNA")
        topology = annotations.pop("topology", "linear")
        if topology not in ("linear", "circular"):
            raise ValueError("topology must be linear or circular")
        return cls(sequence_id=record.id, sequence=sequence, molecule_type=molecule_type,
                   circular=topology == "circular", description=record.description, annotations=annotations)


@simstack_model
class ProteinSequence(Model):
    field_name: str = "ProteinSequence"
    sequence_id: str
    sequence: str
    description: str = ""
    annotations: dict[str, Any] = Field(default_factory=dict)

    @field_validator("annotations", mode="before")
    @classmethod
    def validate_annotations(cls, value):
        return _annotations(value)

    def to_seq(self):
        return Seq(self.sequence)

    def to_seqrecord(self):
        annotations = _annotations(self.annotations)
        annotations["molecule_type"] = "protein"
        return SeqRecord(self.to_seq(), id=self.sequence_id, name=self.sequence_id, description=self.description, annotations=annotations)

    @classmethod
    def from_seqrecord(cls, record):
        sequence, annotations = _record_data(record)
        molecule_type = annotations.pop("molecule_type", "protein")
        if molecule_type != "protein":
            raise ValueError("molecule_type must be protein")
        if "topology" in annotations:
            raise ValueError("topology is unsupported for protein sequences")
        return cls(sequence_id=record.id, sequence=sequence, description=record.description, annotations=annotations)


@simstack_model
class BioMolecularSequenceSystem(Model):
    """Ordered IDs of independently persisted sequences.

    Resolution preserves order and duplicates and raises LookupError on the first
    missing ID. Save sequence records separately before resolving the system.
    """

    field_name: str = "BioMolecularSequenceSystem"
    nucleic_acid_ids: list[ObjectId] = Field(default_factory=list)
    protein_ids: list[ObjectId] = Field(default_factory=list)

    def resolve(self, engine):
        """Resolve using an ODMantic SyncEngine; return (strands, proteins)."""
        def find(model, identifier):
            record = engine.find_one(model, model.id == identifier)
            if record is None:
                raise LookupError(f"Missing {model.__name__} reference: {identifier}")
            return record

        return ([find(NucleicAcidStrand, identifier) for identifier in self.nucleic_acid_ids],
                [find(ProteinSequence, identifier) for identifier in self.protein_ids])

    async def resolve_async(self, engine):
        """Resolve using an ODMantic AIOEngine; return (strands, proteins)."""
        async def find(model, identifier):
            record = await engine.find_one(model, model.id == identifier)
            if record is None:
                raise LookupError(f"Missing {model.__name__} reference: {identifier}")
            return record

        return ([await find(NucleicAcidStrand, identifier) for identifier in self.nucleic_acid_ids],
                [await find(ProteinSequence, identifier) for identifier in self.protein_ids])