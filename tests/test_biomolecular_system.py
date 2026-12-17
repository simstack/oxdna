from unittest.mock import AsyncMock, Mock

import pytest
from odmantic import Model, Reference
from pydantic import ValidationError

from oxdna.models.biomolecular_sequences import BioMolecularSequenceSystem, NucleicAcidStrand, ProteinSequence


def test_odmantic_list_reference_support():
    with pytest.raises(Exception) as error:
        class ListReference(Model):
            strands: list[NucleicAcidStrand] = Reference()

    assert "reference" in str(error.value).lower()


def test_empty_system_and_schema():
    system = BioMolecularSequenceSystem()
    engine = Mock()
    assert system.resolve(engine) == ([], [])
    engine.find_one.assert_not_called()
    schema = BioMolecularSequenceSystem.model_json_schema()
    assert schema["properties"]["nucleic_acid_ids"]["items"]["type"] == "string"
    assert schema["properties"]["protein_ids"]["items"]["type"] == "string"
    assert BioMolecularSequenceSystem.json_schema()
    assert BioMolecularSequenceSystem.ui_schema()
    with pytest.raises(ValidationError):
        BioMolecularSequenceSystem(nucleic_acid_ids=[1])


def test_document_and_ordered_resolution():
    strand = NucleicAcidStrand(id="same", sequence="AC", molecule_type="DNA")
    protein = ProteinSequence(id="same", sequence="AA")
    system = BioMolecularSequenceSystem(nucleic_acid_ids=["same", "same"], protein_ids=["same"])
    document = system.model_dump_doc()
    assert document["nucleic_acid_ids"] == ["same", "same"]
    assert document["protein_ids"] == ["same"]
    restored = BioMolecularSequenceSystem.model_validate_doc(document)

    def find(model, query):
        assert dict(query) == {"_id": {"$eq": "same"}}
        return {NucleicAcidStrand: strand, ProteinSequence: protein}[model]

    engine = Mock()
    engine.find_one.side_effect = find
    assert restored.resolve(engine) == ([strand, strand], [protein])
    assert engine.find_one.call_count == 3


@pytest.mark.parametrize("field,model", [("nucleic_acid_ids", "NucleicAcidStrand"),
                                         ("protein_ids", "ProteinSequence")])
def test_missing_reference(field, model):
    system = BioMolecularSequenceSystem(**{field: ["missing"]})
    engine = Mock()
    engine.find_one.return_value = None
    with pytest.raises(LookupError, match=f"Missing {model} reference: missing"):
        system.resolve(engine)


@pytest.mark.asyncio
async def test_async_resolution_and_missing_reference():
    strand = NucleicAcidStrand(id="s", sequence="AC", molecule_type="RNA")
    protein = ProteinSequence(id="p", sequence="AA")
    system = BioMolecularSequenceSystem(nucleic_acid_ids=["s"], protein_ids=["p"])
    engine = Mock()
    engine.find_one = AsyncMock(side_effect=[strand, protein])
    assert await system.resolve_async(engine) == ([strand], [protein])
    assert dict(engine.find_one.await_args_list[0].args[1]) == {"_id": {"$eq": "s"}}
    assert dict(engine.find_one.await_args_list[1].args[1]) == {"_id": {"$eq": "p"}}
    engine.find_one = AsyncMock(return_value=None)
    with pytest.raises(LookupError, match="NucleicAcidStrand reference: s"):
        await system.resolve_async(engine)