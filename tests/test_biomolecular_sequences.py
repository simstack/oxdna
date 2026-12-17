import json

import pytest
from Bio.Seq import Seq
from Bio.SeqFeature import SeqFeature
from Bio.SeqRecord import SeqRecord
from bson import ObjectId as BSONObjectId
from odmantic import ObjectId
from pydantic import ValidationError

from oxdna.models.biomolecular_sequences import BioMolecularSequenceSystem, NucleicAcidStrand, ProteinSequence


@pytest.mark.parametrize("molecule_type", ["DNA", "RNA"])
@pytest.mark.parametrize("circular", [False, True])
def test_nucleic_round_trip(molecule_type, circular):
    strand = NucleicAcidStrand(
        sequence_id="biological-id", sequence="aCGUN", molecule_type=molecule_type,
        circular=circular, description="a strand", annotations={"nested": [1, None, {"ok": True}]},
    )
    record = strand.to_seqrecord()
    assert str(strand.to_seq()) == "aCGUN"
    assert record.annotations["molecule_type"] == molecule_type
    assert record.annotations["topology"] == ("circular" if circular else "linear")
    restored = NucleicAcidStrand.from_seqrecord(record)
    assert (restored.sequence_id, restored.sequence, restored.molecule_type, restored.circular, restored.description) == (
        strand.sequence_id, strand.sequence, molecule_type, circular, strand.description,
    )
    assert restored.annotations == strand.annotations
    assert record.id == record.name == "biological-id"
    assert isinstance(strand.id, ObjectId)
    assert json.loads(strand.model_dump_json())["id"] == str(strand.id)
    assert strand.model_dump_doc()["_id"] == strand.id
    assert NucleicAcidStrand.model_validate_doc(strand.model_dump_doc()).id == strand.id
    assert NucleicAcidStrand.model_json_schema()["properties"]["id"]["type"] == "string"


def test_protein_round_trip():
    protein = ProteinSequence(sequence_id="p1", sequence="MetX*", description="protein", annotations={"source": "test"})
    record = protein.to_seqrecord()
    assert str(protein.to_seq()) == "MetX*"
    assert record.annotations == {"source": "test", "molecule_type": "protein"}
    restored = ProteinSequence.from_seqrecord(record)
    assert (restored.sequence_id, restored.sequence, restored.description, restored.annotations) == (
        protein.sequence_id, protein.sequence, protein.description, protein.annotations,
    )


def test_reserved_metadata_policy():
    record = SeqRecord(Seq("AC"), id="s", description="d", annotations={"molecule_type": "DNA"})
    strand = NucleicAcidStrand.from_seqrecord(record)
    assert not strand.circular
    assert strand.annotations == {}
    with pytest.raises(ValueError, match="molecule_type"):
        NucleicAcidStrand.from_seqrecord(SeqRecord(Seq("AC"), id="s"))
    with pytest.raises(ValueError, match="molecule_type"):
        ProteinSequence.from_seqrecord(record)
    with pytest.raises(ValueError, match="topology"):
        NucleicAcidStrand.from_seqrecord(SeqRecord(Seq("AC"), annotations={"molecule_type": "DNA", "topology": "unknown"}))
    with pytest.raises(ValueError, match="topology"):
        ProteinSequence.from_seqrecord(SeqRecord(Seq("AC"), annotations={"topology": "circular"}))
    assert ProteinSequence.from_seqrecord(SeqRecord(Seq("AC"), id="p")).sequence_id == "p"
    with pytest.raises(ValidationError, match="reserved"):
        NucleicAcidStrand(sequence_id="s", sequence="AC", molecule_type="DNA", annotations={"topology": "linear"})


@pytest.mark.parametrize("annotations", [
    {"bad": float("nan")}, {"bad": float("inf")}, {"bad": (1, 2)},
    {"bad": {1: "value"}}, {"bad": object()},
])
def test_reject_non_json_annotations(annotations):
    with pytest.raises(ValidationError, match="JSON"):
        ProteinSequence(sequence_id="p", sequence="AA", annotations=annotations)
    with pytest.raises(ValueError, match="JSON"):
        ProteinSequence.from_seqrecord(SeqRecord(Seq("AA"), annotations=annotations))


def test_reject_unsupported_record_data():
    with pytest.raises(ValueError, match="features"):
        ProteinSequence.from_seqrecord(SeqRecord(Seq("AA"), features=[SeqFeature()]))
    with pytest.raises(ValueError, match="undefined"):
        ProteinSequence.from_seqrecord(SeqRecord(Seq(None, length=2)))
    with pytest.raises(ValueError, match="undefined"):
        ProteinSequence.from_seqrecord(SeqRecord(Seq({0: "A"}, length=2)))
    with pytest.raises(ValueError, match="letter_annotations"):
        ProteinSequence.from_seqrecord(SeqRecord(Seq("AA"), letter_annotations={"quality": [1, 2]}))
    with pytest.raises(ValueError, match="dbxrefs"):
        ProteinSequence.from_seqrecord(SeqRecord(Seq("AA"), dbxrefs=["x"]))


def test_invalid_molecule_type_and_id():
    with pytest.raises(ValidationError):
        NucleicAcidStrand(sequence_id="s", sequence="AC", molecule_type="protein")
    with pytest.raises(ValidationError):
        ProteinSequence(id=123, sequence_id="p", sequence="AA")
    with pytest.raises(ValidationError):
        ProteinSequence(id="not-an-objectid", sequence_id="p", sequence="AA")


def test_annotations_are_isolated_and_revalidated_on_conversion():
    annotations = {"nested": [1]}
    protein = ProteinSequence(sequence_id="p", sequence="AA", annotations=annotations)
    annotations["nested"].append(2)
    assert protein.annotations == {"nested": [1]}
    record = protein.to_seqrecord()
    record.annotations["nested"].append(3)
    assert protein.annotations == {"nested": [1]}
    protein.annotations["nested"].append(float("nan"))
    with pytest.raises(ValueError, match="JSON"):
        protein.to_seqrecord()


def test_cyclic_annotations_rejected():
    cycle = []
    cycle.append(cycle)
    with pytest.raises(ValidationError, match="circular JSON"):
        ProteinSequence(sequence_id="p", sequence="AA", annotations={"cycle": cycle})


def test_objectid_reference_round_trips():
    identifier = ObjectId()
    system = BioMolecularSequenceSystem(nucleic_acid_ids=[str(identifier), identifier], protein_ids=[str(identifier)])
    assert system.nucleic_acid_ids == [identifier, identifier]
    assert all(isinstance(value, BSONObjectId) for value in system.nucleic_acid_ids + system.protein_ids)
    document = system.model_dump_doc()
    assert document["nucleic_acid_ids"] == [identifier, identifier]
    assert isinstance(document["protein_ids"][0], BSONObjectId)
    assert BioMolecularSequenceSystem.model_validate_doc(document) == system
    assert json.loads(system.model_dump_json())["nucleic_acid_ids"] == [str(identifier)] * 2
    assert BioMolecularSequenceSystem.model_validate_json(system.model_dump_json()) == system


@pytest.mark.parametrize("field", ["nucleic_acid_ids", "protein_ids"])
def test_invalid_reference_text(field):
    with pytest.raises(ValidationError):
        BioMolecularSequenceSystem(**{field: ["not-an-objectid"]})


def test_sync_and_async_resolution():
    import asyncio

    strand = NucleicAcidStrand(sequence_id="s", sequence="AC", molecule_type="DNA")
    protein = ProteinSequence(sequence_id="p", sequence="AA")
    system = BioMolecularSequenceSystem(nucleic_acid_ids=[strand.id, strand.id], protein_ids=[protein.id])
    records = {strand.id: strand, protein.id: protein}
    calls = []

    class Engine:
        def find_one(self, model, query):
            identifier = query["_id"]["$eq"]
            assert isinstance(identifier, ObjectId)
            calls.append((model, identifier))
            return records.get(identifier)

    class AsyncEngine:
        async def find_one(self, model, query):
            return Engine().find_one(model, query)

    expected = ([strand, strand], [protein])
    assert system.resolve(Engine()) == expected
    assert asyncio.run(system.resolve_async(AsyncEngine())) == expected
    assert calls == [(NucleicAcidStrand, strand.id), (NucleicAcidStrand, strand.id), (ProteinSequence, protein.id)] * 2
    del records[strand.id]
    with pytest.raises(LookupError, match=str(strand.id)):
        system.resolve(Engine())
    with pytest.raises(LookupError, match=str(strand.id)):
        asyncio.run(system.resolve_async(AsyncEngine()))