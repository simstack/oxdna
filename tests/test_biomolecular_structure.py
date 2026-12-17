import pytest
from bson import BSON
from pydantic import ValidationError

import oxdna.models as models
from oxdna.models import biopython_records
from oxdna.models import (
    AtomGroup, AtomRecord, ChainRecord, ModelRecord, ResidueRecord,
    ResidueVariant, StructureRecord,
)


def test_public_structure_records_are_canonical_classes():
    for name in (
        "AtomGroup", "AtomRecord", "ChainRecord", "ModelRecord", "ResidueRecord",
        "ResidueVariant", "StructureRecord",
    ):
        assert getattr(models, name) is getattr(biopython_records, name)


def atom(altloc=" ", **kwargs):
    return AtomRecord(name="CA", full_name=" CA ", coordinates=[1, 2, 3], altloc=altloc, **kwargs)


def hierarchy():
    structure = StructureRecord(structure_id="example", model_count=1)
    model = ModelRecord(structure=structure, model_id=0, serial_number=1, position=0, chain_count=1)
    chain = ChainRecord(model=model, chain_id="A", position=0, residue_count=1)
    return structure, model, chain


def test_bson_serialization_and_disorder():
    structure, model, chain = hierarchy()
    for record, field in [(structure, "model_count"), (model, "chain_count"), (chain, "residue_count")]:
        assert BSON(BSON.encode(record.model_dump_doc())).decode()[field] == 1
    group = AtomGroup(disordered=True, alternatives=[atom("B"), atom("A", anisou=[1] * 6,
                      sigatm=[2] * 5, siguij=[3] * 6, occupancy=0.5, bfactor=12)], selected_altloc="A")
    residue = ResidueRecord(chain=chain, hetero_flag=" ", sequence_number=12, insertion_code="A",
                            position=1, disordered=True, variants=[
                                ResidueVariant(residue_name="SER", segment_id=" ", atoms=[group]),
                                ResidueVariant(residue_name="CYS", segment_id="", atoms=[]),
                            ], selected_residue_name="SER")
    for record, parent_name, parent in [(model, "structure", structure), (chain, "model", model),
                                        (residue, "chain", chain)]:
        document = BSON(BSON.encode(record.model_dump_doc())).decode()
        assert document[parent_name] == parent.id
    document = BSON(BSON.encode(residue.model_dump_doc())).decode()
    assert [variant["residue_name"] for variant in document["variants"]] == ["SER", "CYS"]
    saved_group = document["variants"][0]["atoms"][0]
    assert [item["altloc"] for item in saved_group["alternatives"]] == ["B", "A"]
    assert saved_group["selected_altloc"] == "A"
    assert saved_group["alternatives"][0]["coordinates"] == [1.0, 2.0, 3.0]
    assert document["selected_residue_name"] == "SER"


@pytest.mark.parametrize("coordinates", [[1, 2], [1, 2, 3, 4], [1, float('nan'), 3]])
def test_invalid_coordinates(coordinates):
    with pytest.raises(ValidationError):
        AtomRecord(name="CA", full_name=" CA ", coordinates=coordinates)


def test_invalid_identifiers_and_positions():
    structure, model, chain = hierarchy()
    for record_type, kwargs, field in [
        (StructureRecord, {"structure_id": "s"}, "model_count"),
        (ModelRecord, {"structure": structure, "model_id": 0, "position": 0}, "chain_count"),
        (ChainRecord, {"model": model, "chain_id": "A", "position": 0}, "residue_count"),
    ]:
        with pytest.raises(ValidationError):
            record_type(**kwargs)
        with pytest.raises(ValidationError):
            record_type(**kwargs, **{field: -1})
    with pytest.raises(ValidationError):
        StructureRecord(structure_id="", model_count=0)
    with pytest.raises(ValidationError):
        ModelRecord(structure=structure, model_id=0, position=-1, chain_count=0)
    with pytest.raises(ValidationError):
        ChainRecord(model=model, chain_id="", position=0, residue_count=0)
    with pytest.raises(ValidationError):
        ResidueRecord(chain=chain, hetero_flag=" ", sequence_number=1, insertion_code="", position=0, variants=[])


def test_invalid_disorder():
    _, _, chain = hierarchy()
    with pytest.raises(ValidationError):
        AtomGroup(disordered=True, alternatives=[atom("A")], selected_altloc="B")
    with pytest.raises(ValidationError):
        AtomGroup(disordered=True, alternatives=[atom("A"), atom("A")], selected_altloc="A")
    with pytest.raises(ValidationError):
        AtomGroup(alternatives=[atom("A"), atom("B")])
    variant = ResidueVariant(residue_name="ALA", segment_id="")
    with pytest.raises(ValidationError):
        ResidueRecord(chain=chain, hetero_flag=" ", sequence_number=1, insertion_code=" ", position=0,
                      disordered=True, variants=[variant], selected_residue_name="GLY")
    with pytest.raises(ValidationError):
        ResidueVariant(residue_name="ALA", segment_id="", atoms=[AtomGroup(alternatives=[atom()])] * 2)


class MemoryEngine:
    def __init__(self):
        self.records = []

    async def save(self, record):
        self.records.append(record)

    async def find(self, model, query):
        return [r for r in self.records if type(r) is model and
                all(r.model_dump_doc().get(k) == v["$eq"] for k, v in query.items())][::-1]

    async def find_one(self, model, query):
        return next(iter(await self.find(model, query)), None)


def sample_structure():
    import numpy as np
    from Bio.PDB.Atom import Atom, DisorderedAtom
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Model import Model
    from Bio.PDB.Residue import Residue, DisorderedResidue
    from Bio.PDB.Structure import Structure

    structure = Structure("example")
    for model_id in (4, 1):
        model = Model(model_id, serial_num=model_id + 10)
        structure.add(model)
        for chain_id in ("B", "A"):
            chain = Chain(chain_id)
            model.add(chain)
            chain.add(Residue(("W", 8, " "), "HOH", ""))
            wrapper = DisorderedResidue((" ", 12, "A"))
            chain.add(wrapper)
            for name in ("SER", "CYS"):
                residue = Residue(wrapper.id, name, "seg")
                wrapper.disordered_add(residue)
                group = DisorderedAtom("CA")
                residue.add(group)
                residue.flag_disordered()
                for alt in ("B", "A"):
                    a = Atom("CA", np.array([1., 2., 3.]), 12., 0.5, alt, " CA ", 7, element="C")
                    a.set_anisou(np.array([1.] * 6))
                    a.set_sigatm(np.array([2.] * 5))
                    a.set_siguij(np.array([3.] * 6))
                    group.disordered_add(a)
                group.disordered_select("B")
            wrapper.disordered_select("SER")
            ligand = Residue(("H_LIG", 3, " "), "LIG", "")
            chain.add(ligand)
            ligand.add(Atom("N", np.array([4., 5., 6.]), None, None, " ", " N  ", None, element="N"))
    return structure


@pytest.mark.asyncio
async def test_adapter_round_trip():
    from oxdna.util import load_structure, save_structure

    engine = MemoryEngine()
    root = await save_structure(engine, sample_structure())
    result = await load_structure(engine, root)
    assert [m.id for m in result] == [4, 1]
    assert result[4].serial_num == 14
    assert [c.id for c in result[4]] == ["B", "A"]
    chain = result[4]["B"]
    assert [r.id for r in chain] == [("W", 8, " "), (" ", 12, "A"), ("H_LIG", 3, " ")]
    wrapper = chain[(" ", 12, "A")]
    assert list(wrapper.child_dict) == ["SER", "CYS"]
    assert wrapper.selected_child.resname == "SER"
    group = wrapper.child_dict["SER"]["CA"]
    assert list(group.child_dict) == ["B", "A"]
    assert group.selected_child.altloc == "B"
    a = group.selected_child
    assert list(a.coord) == [1, 2, 3]
    assert (a.fullname, a.serial_number, a.element, a.occupancy, a.bfactor) == (" CA ", 7, "C", 0.5, 12)
    assert list(a.anisou_array) == [1] * 6
    assert list(a.sigatm_array) == [2] * 5
    assert list(a.siguij_array) == [3] * 6
    a = chain[("H_LIG", 3, " ")]["N"]
    assert a.occupancy is None and a.bfactor is None and a.get_anisou() is None


@pytest.mark.asyncio
async def test_empty_missing_and_invalid_hierarchy():
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Model import Model
    from Bio.PDB.Structure import Structure
    from oxdna.util import load_structure, save_structure

    engine = MemoryEngine()
    root = await save_structure(engine, Structure("empty"))
    assert len(await load_structure(engine, root)) == 0
    source = Structure("nested-empty")
    source.add(Model(0))
    source.add(Model(1))
    source[1].add(Chain("A"))
    loaded = await load_structure(engine, await save_structure(engine, source))
    assert len(loaded[0]) == 0 and len(loaded[1]["A"]) == 0
    with pytest.raises(LookupError):
        await load_structure(engine, StructureRecord(structure_id="missing", model_count=0))
    source = sample_structure()
    source.child_list.append(source.child_list[0])
    with pytest.raises(ValueError, match="duplicate model"):
        await save_structure(engine, source)
    root = await save_structure(engine, sample_structure())
    models = [r for r in engine.records if isinstance(r, ModelRecord) and r.structure.id == root.id]
    models[1].position = 2
    with pytest.raises(ValueError, match="positions"):
        await load_structure(engine, root)


@pytest.mark.asyncio
@pytest.mark.parametrize("child_type,parent_field,remove_all", [
    (ModelRecord, "structure", False), (ModelRecord, "structure", True),
    (ChainRecord, "model", False), (ChainRecord, "model", True),
    (ResidueRecord, "chain", False), (ResidueRecord, "chain", True),
])
async def test_missing_trailing_or_all_children(child_type, parent_field, remove_all):
    from oxdna.util import load_structure, save_structure

    engine = MemoryEngine()
    root = await save_structure(engine, sample_structure())
    first = next(r for r in engine.records if type(r) is child_type)
    parent_id = getattr(first, parent_field).id
    children = [r for r in engine.records if type(r) is child_type and
                getattr(r, parent_field).id == parent_id]
    removed = children if remove_all else [max(children, key=lambda r: r.position)]
    for child in removed:
        engine.records.remove(child)
    with pytest.raises(ValueError, match="count"):
        await load_structure(engine, root)


@pytest.mark.asyncio
async def test_malformed_records_and_optional_disorder():
    from oxdna.util import load_structure, save_structure

    source = sample_structure()
    source[4].serial_num = None
    alternative = source[4]["B"][(" ", 12, "A")].child_dict["SER"]["CA"].child_dict["B"]
    alternative.occupancy = None
    alternative.element = None
    engine = MemoryEngine()
    root = await save_structure(engine, source)
    loaded = await load_structure(engine, root)
    assert loaded[4].serial_num is None
    loaded_atom = loaded[4]["B"][(" ", 12, "A")].child_dict["SER"]["CA"].child_dict["B"]
    assert loaded_atom.occupancy is None and loaded_atom.element is None
    residue = next(r for r in engine.records if isinstance(r, ResidueRecord) and r.disordered)
    object.__setattr__(residue, "selected_residue_name", "missing")
    with pytest.raises(ValueError, match="selected residue"):
        await load_structure(engine, root)


@pytest.mark.asyncio
async def test_mongodb_round_trip():
    import os
    from uuid import uuid4

    from motor.motor_asyncio import AsyncIOMotorClient
    from odmantic import AIOEngine
    from pymongo.errors import ServerSelectionTimeoutError
    from oxdna.util import load_structure, save_structure

    uri = os.environ.get("OXDNA_TEST_MONGODB_URI", "mongodb://127.0.0.1:27017")
    client = AsyncIOMotorClient(uri, serverSelectionTimeoutMS=1000)
    database = "oxdna_structure_test_" + uuid4().hex
    connected = False
    try:
        try:
            await client.admin.command("ping")
        except ServerSelectionTimeoutError:
            if "OXDNA_TEST_MONGODB_URI" in os.environ:
                raise
            pytest.skip("local MongoDB is unavailable")
        connected = True
        engine = AIOEngine(client=client, database=database)
        root = await save_structure(engine, sample_structure())
        result = await load_structure(engine, root)
        assert [m.id for m in result] == [4, 1]
        group = result[4]["B"][(" ", 12, "A")].child_dict["SER"]["CA"]
        assert list(group.child_dict) == ["B", "A"]
        assert group.selected_child.altloc == "B"
    finally:
        if connected:
            await client.drop_database(database)
        client.close()