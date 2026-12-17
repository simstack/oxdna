"""Asynchronous persistence of the supported Bio.PDB hierarchy.

Saves are not transactional: a failure can leave partial documents. Deletion
does not cascade. Arbitrary xtra, headers and bonds are not preserved; large
residues are subject to MongoDB's document-size limit. Records written before
child counts were introduced require migration before they can be loaded.
"""

import numpy as np
from Bio.PDB.Atom import Atom, DisorderedAtom
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Residue import DisorderedResidue, Residue
from Bio.PDB.Structure import Structure

from oxdna.models.biopython_records import (
    AtomGroup, AtomRecord, ChainRecord, ModelRecord, ResidueRecord,
    ResidueVariant, StructureRecord,
)


def _unique(items, key, label):
    keys = [key(item) for item in items]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate {label}")


def _atom_record(atom):
    def vector(value):
        return None if value is None else [float(x) for x in value]

    return AtomRecord(name=atom.get_name(), full_name=atom.get_fullname(),
                      coordinates=vector(atom.get_coord()), serial_number=atom.get_serial_number(),
                      element=atom.element, occupancy=atom.get_occupancy(), bfactor=atom.get_bfactor(),
                      altloc=atom.get_altloc(), anisou=vector(atom.get_anisou()),
                      sigatm=vector(atom.get_sigatm()), siguij=vector(atom.get_siguij()))


def _variant(residue):
    groups = []
    _unique(residue.child_list, lambda a: a.id, "atom identifier")
    for atom in residue.child_list:
        if isinstance(atom, DisorderedAtom):
            alternatives = list(atom.child_dict.values())
            if atom.selected_child not in alternatives:
                raise ValueError("missing selected atom alternative")
            if any(key != child.altloc or child.name != atom.id for key, child in atom.child_dict.items()):
                raise ValueError("atom alternative identifier mismatch")
            groups.append(AtomGroup(disordered=True, alternatives=[_atom_record(a) for a in alternatives],
                                    selected_altloc=atom.selected_child.get_altloc()))
        else:
            groups.append(AtomGroup(alternatives=[_atom_record(atom)]))
    return ResidueVariant(residue_name=residue.resname, segment_id=residue.segid, atoms=groups)


async def save_structure(engine, structure):
    """Save parents before children and return the new structure record."""
    if not isinstance(structure, Structure):
        raise TypeError("structure must be a Bio.PDB Structure")
    _unique(structure.child_list, lambda m: m.id, "model identifier")
    root = StructureRecord(structure_id=structure.id, model_count=len(structure.child_list))
    await engine.save(root)
    for mi, model in enumerate(structure.child_list):
        _unique(model.child_list, lambda c: c.id, "chain identifier")
        mr = ModelRecord(structure=root, model_id=model.id, serial_number=model.serial_num, position=mi,
                         chain_count=len(model.child_list))
        await engine.save(mr)
        for ci, chain in enumerate(model.child_list):
            _unique(chain.child_list, lambda r: r.id, "residue identifier")
            cr = ChainRecord(model=mr, chain_id=chain.id, position=ci, residue_count=len(chain.child_list))
            await engine.save(cr)
            for ri, residue in enumerate(chain.child_list):
                disordered = isinstance(residue, DisorderedResidue)
                variants = list(residue.child_dict.values()) if disordered else [residue]
                if disordered and residue.selected_child not in variants:
                    raise ValueError("missing selected residue alternative")
                if disordered and any(key != child.resname for key, child in residue.child_dict.items()):
                    raise ValueError("residue alternative name mismatch")
                if any(v.id != residue.id for v in variants):
                    raise ValueError("residue alternative identifier mismatch")
                hetero, number, insertion = residue.id
                rr = ResidueRecord(chain=cr, hetero_flag=hetero, sequence_number=number,
                                   insertion_code=insertion, position=ri, disordered=disordered,
                                   variants=[_variant(v) for v in variants],
                                   selected_residue_name=residue.selected_child.resname if disordered else None)
                await engine.save(rr)
    return root


def _ordered(records, identifier, label, expected_count):
    records = [type(record).model_validate(record.model_dump()) for record in records]
    if len(records) != expected_count:
        raise ValueError(f"{label} count mismatch: expected {expected_count}, found {len(records)}")
    records = sorted(records, key=lambda record: record.position)
    if [r.position for r in records] != list(range(len(records))):
        raise ValueError(f"missing or duplicate {label} positions")
    _unique(records, identifier, f"{label} identifier")
    return records


def _make_atom(record):
    atom = Atom(record.name, np.array(record.coordinates, dtype=float), record.bfactor,
                record.occupancy, record.altloc, record.full_name, record.serial_number,
                element=record.element)
    atom.element = record.element
    for name in ("anisou", "sigatm", "siguij"):
        value = getattr(record, name)
        if value is not None:
            getattr(atom, "set_" + name)(np.array(value, dtype=float))
    return atom


def _make_variant(identifier, variant):
    residue = Residue(identifier, variant.residue_name, variant.segment_id)
    for group in variant.atoms:
        if group.disordered:
            atom = DisorderedAtom(group.alternatives[0].name)
            residue.add(atom)
            residue.flag_disordered()
            for alternative in group.alternatives:
                child = _make_atom(alternative)
                child.flag_disorder()
                child.set_parent(residue)
                atom.child_dict[child.altloc] = child
            atom.disordered_select(group.selected_altloc)
            occupancies = [a.occupancy for a in atom.child_dict.values() if a.occupancy is not None]
            if occupancies:
                atom.last_occupancy = max(occupancies)
        else:
            residue.add(_make_atom(group.alternatives[0]))
    return residue


async def load_structure(engine, record):
    """Load a persisted structure and its explicitly queried descendants."""
    if not isinstance(record, StructureRecord):
        raise TypeError("record must be a StructureRecord")
    root = await engine.find_one(StructureRecord, StructureRecord.id == record.id)
    if root is None:
        raise LookupError(f"missing StructureRecord: {record.id}")
    root = StructureRecord.model_validate(root.model_dump())
    structure = Structure(root.structure_id)
    models = await engine.find(ModelRecord, ModelRecord.structure == root.id)
    for mr in _ordered(models, lambda r: r.model_id, "model", root.model_count):
        model = Model(mr.model_id, serial_num=mr.serial_number)
        model.serial_num = mr.serial_number
        structure.add(model)
        chains = await engine.find(ChainRecord, ChainRecord.model == mr.id)
        for cr in _ordered(chains, lambda r: r.chain_id, "chain", mr.chain_count):
            chain = Chain(cr.chain_id)
            model.add(chain)
            residues = await engine.find(ResidueRecord, ResidueRecord.chain == cr.id)
            for rr in _ordered(residues, lambda r: (r.hetero_flag, r.sequence_number, r.insertion_code),
                               "residue", cr.residue_count):
                identifier = (rr.hetero_flag, rr.sequence_number, rr.insertion_code)
                if rr.disordered:
                    residue = DisorderedResidue(identifier)
                    chain.add(residue)
                    for variant in rr.variants:
                        residue.disordered_add(_make_variant(identifier, variant))
                    residue.disordered_select(rr.selected_residue_name)
                else:
                    chain.add(_make_variant(identifier, rr.variants[0]))
    return structure