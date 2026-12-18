"""Build and relax a DNA complex from sequence alignments."""

from collections import Counter
from pathlib import Path
import shutil

import numpy as np
from Bio.PDB.Model import Model
from Bio.PDB.Structure import Structure

from oxdna.util.dna_alignment import align_dna_strands
from oxdna.util.dna_geometry import build_atomistic_strand
from oxdna.util.execution import log_problems, run_oxdna
from oxdna.util.fusion_score import convert_structure_to_oxdna
from oxdna.util.oxdna_io import bond_op, fill_template, write_configuration, write_json, write_topology
from oxdna.util.sequence_parameters import copy_bundled_sequence_parameters


_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
_COMPLEMENTS = {"A": "T", "T": "A", "C": "G", "G": "C"}
_GROUP_SPACING_ANGSTROM = 60.0


def _validate_strands(strands):
    strands = list(strands)
    if len(strands) < 2:
        raise ValueError("at least two DNA strands are required")
    if len(strands) > len(_CHAIN_IDS):
        raise ValueError(f"at most {len(_CHAIN_IDS)} DNA strands can be represented")
    for strand in strands:
        if strand.molecule_type != "DNA":
            raise ValueError(f"strand {strand.sequence_id} is {strand.molecule_type}, not DNA")
        if strand.circular:
            raise ValueError(f"DNA strand {strand.sequence_id} must be linear")
        sequence = strand.sequence.upper()
        if not sequence:
            raise ValueError(f"DNA strand {strand.sequence_id} must not be empty")
        invalid = sorted(set(sequence) - set(_COMPLEMENTS))
        if invalid:
            raise ValueError(
                f"DNA strand {strand.sequence_id} must contain canonical A, C, G, and T bases; "
                f"found {''.join(invalid)}"
            )
    return strands


def _complementary_contacts(pair):
    contacts = []
    current_run = 0
    longest_run = 0
    previous = None
    for column in pair.columns:
        if (column.strand_a_index is None or column.strand_b_index is None
                or not column.is_complementary):
            current_run = 0
            previous = None
            continue
        contacts.append(column)
        if (previous is not None and column.strand_a_index == previous.strand_a_index + 1
                and column.strand_b_index == previous.strand_b_index - 1):
            current_run += 1
        else:
            current_run = 1
        longest_run = max(longest_run, current_run)
        previous = column
    return contacts, longest_run


def _select_alignments(aligned_pairs):
    candidates = []
    for pair in aligned_pairs:
        contacts, longest_run = _complementary_contacts(pair)
        candidates.append({
            "pair_index": pair.pair_index,
            "strand_a_index": None,
            "strand_b_index": None,
            "pair": pair,
            "contacts": contacts,
            "longest_run": longest_run,
        })

    # Pair indexes from align_dna_strands follow combinations(strands, 2), so
    # resolve each pair's strand indices by matching the original strand objects.
    strands = []
    for pair in aligned_pairs:
        for strand in (pair.strand_a, pair.strand_b):
            if not any(existing is strand for existing in strands):
                strands.append(strand)
    for candidate in candidates:
        pair = candidate["pair"]
        candidate["strand_a_index"] = next(
            index for index, strand in enumerate(strands) if strand is pair.strand_a
        )
        candidate["strand_b_index"] = next(
            index for index, strand in enumerate(strands) if strand is pair.strand_b
        )

    candidates.sort(key=lambda candidate: (
        -candidate["longest_run"], -len(candidate["contacts"]), candidate["pair_index"],
    ))
    used_strands = set()
    for candidate in candidates:
        candidate["selected"] = False
        if not candidate["contacts"]:
            candidate["selection_reason"] = "no_complementary_contacts"
            continue
        strand_indices = {candidate["strand_a_index"], candidate["strand_b_index"]}
        if strand_indices & used_strands:
            candidate["selection_reason"] = "strand_already_assigned"
            continue
        candidate["selected"] = True
        candidate["selection_reason"] = "selected"
        used_strands.update(strand_indices)
    return candidates


def _alignment_rows(candidates, chain_ids):
    rows = []
    for candidate in candidates:
        if not candidate["selected"]:
            continue
        pair = candidate["pair"]
        for column in candidate["contacts"]:
            rows.append({
                "strand_a_chain": chain_ids[candidate["strand_a_index"]],
                "strand_a_position": int(column.strand_a_index) + 1,
                "strand_a_base": column.strand_a_base,
                "strand_a_sequence_id": pair.strand_a.sequence_id,
                "strand_b_chain": chain_ids[candidate["strand_b_index"]],
                "strand_b_position": int(column.strand_b_index) + 1,
                "strand_b_base": column.strand_b_base,
                "strand_b_sequence_id": pair.strand_b.sequence_id,
                "is_complementary": "yes",
            })
    return rows


def _assignment_report(candidates):
    return [
        {
            "pair_index": candidate["pair_index"],
            "strand_a_index": candidate["strand_a_index"],
            "strand_b_index": candidate["strand_b_index"],
            "strand_a_sequence_id": candidate["pair"].strand_a.sequence_id,
            "strand_b_sequence_id": candidate["pair"].strand_b.sequence_id,
            "longest_complementary_run": candidate["longest_run"],
            "selected": candidate["selected"],
            "selection_reason": candidate["selection_reason"],
            "contacts": [
                {
                    "strand_a_position": int(column.strand_a_index) + 1,
                    "strand_b_position": int(column.strand_b_index) + 1,
                    "strand_a_base": column.strand_a_base,
                    "strand_b_base": column.strand_b_base,
                }
                for column in candidate["contacts"]
            ],
        }
        for candidate in candidates
    ]


def _translate_chain(chain, offset):
    for residue in chain:
        for atom in residue:
            atom.set_coord(atom.coord + offset)
        if "virtual_P" in residue.xtra:
            residue.xtra["virtual_P"] = residue.xtra["virtual_P"] + offset


def build_complex_system(strands):
    """Return native topology, ideal starting geometry and nonoverlapping pairs.

    Pairwise antiparallel alignments are ranked by their longest contiguous
    complementary run, then by total complementary contacts. A greedy pass
    selects disjoint strand pairs; each input strand appears in the topology
    exactly once, and only complementary alignment columns become restraints.
    """
    strands = _validate_strands(strands)
    aligned_pairs = align_dna_strands(strands)
    candidates = _select_alignments(aligned_pairs)
    if not any(candidate["selected"] for candidate in candidates):
        raise ValueError("the DNA strands have no complementary contacts")

    chain_ids = _CHAIN_IDS[:len(strands)]
    structure = Structure("build_complex")
    model = Model(0, serial_num=1)
    structure.add(model)
    chains = {}
    serial_number = 1
    placed = set()
    group_index = 0
    for candidate in candidates:
        if not candidate["selected"]:
            continue
        index_a = candidate["strand_a_index"]
        index_b = candidate["strand_b_index"]
        pair = candidate["pair"]
        offsets = [
            column.strand_a_index - (len(pair.strand_b.sequence) - 1 - column.strand_b_index)
            for column in candidate["contacts"]
            if column.strand_a_index is not None and column.strand_b_index is not None
        ]
        register = sorted(Counter(offsets).items(), key=lambda item: (-item[1], abs(item[0]), item[0]))[0][0]
        origin = np.array([group_index * _GROUP_SPACING_ANGSTROM, 0.0, 0.0])
        chain_a, serial_number = build_atomistic_strand(
            pair.strand_a.sequence, chain_ids[index_a], range(len(pair.strand_a.sequence)),
            "A", serial_number,
        )
        positions_b = [len(pair.strand_b.sequence) - 1 - index + register
                       for index in range(len(pair.strand_b.sequence))]
        chain_b, serial_number = build_atomistic_strand(
            pair.strand_b.sequence, chain_ids[index_b], positions_b, "B", serial_number,
        )
        for chain in (chain_a, chain_b):
            _translate_chain(chain, origin)
        chains[index_a] = chain_a
        chains[index_b] = chain_b
        placed.update((index_a, index_b))
        group_index += 1

    for strand_index, strand in enumerate(strands):
        if strand_index in placed:
            continue
        chain, serial_number = build_atomistic_strand(
            strand.sequence, chain_ids[strand_index], range(len(strand.sequence)), "A", serial_number,
        )
        origin = np.array([group_index * _GROUP_SPACING_ANGSTROM, 0.0, 0.0])
        _translate_chain(chain, origin)
        chains[strand_index] = chain
        group_index += 1

    for strand_index in range(len(strands)):
        model.add(chains[strand_index])

    rows = _alignment_rows(candidates, chain_ids)
    topology, configuration, pairs, box_size = convert_structure_to_oxdna(
        structure,
        rows,
        resolve_intercomplex_clashes=False,
        check_overlap_sites=False,
    )
    return topology, configuration, pairs, _assignment_report(candidates), box_size


def annealing_schedule(start_temperature_C, end_temperature_C, stages):
    """Return an inclusive linear temperature schedule with exact endpoints."""
    if stages < 2:
        raise ValueError("annealing requires at least two stages to include both endpoints")
    if not np.isfinite(start_temperature_C) or not np.isfinite(end_temperature_C):
        raise ValueError("annealing temperatures must be finite")
    if start_temperature_C <= -273.15 or end_temperature_C <= -273.15:
        raise ValueError("annealing temperatures must be above absolute zero")
    values = [
        float(start_temperature_C)
        + (float(end_temperature_C) - float(start_temperature_C)) * index / (stages - 1)
        for index in range(stages)
    ]
    values[0] = float(start_temperature_C)
    values[-1] = float(end_temperature_C)
    return values


def _settings_value(settings, name):
    value = getattr(settings, name)
    return getattr(value, "value", value)


def summarize_alignment_contacts(path, pairs, expected_step):
    """Count restrained pairs in the final hb_list record, rejecting stale output."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"alignment contact observation is missing: {path}")

    observations = []
    for line_number, raw_line in enumerate(path.read_text().splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if "#" in line:
            step_text = line.split("#", 1)[0].strip()
            try:
                step = int(step_text)
            except ValueError as exc:
                raise ValueError(f"invalid hb_list step on line {line_number} of {path}") from exc
            observations.append({"step": step, "pairs": set()})
            continue
        if not observations:
            raise ValueError(f"hb_list pair appears before a step record on line {line_number} of {path}")
        values = line.split()
        if len(values) != 2:
            raise ValueError(f"invalid hb_list pair on line {line_number} of {path}")
        try:
            pair = tuple(sorted(int(value) for value in values))
        except ValueError as exc:
            raise ValueError(f"invalid hb_list pair on line {line_number} of {path}") from exc
        observations[-1]["pairs"].add(pair)

    if not observations:
        raise ValueError(f"alignment contact observation contains no records: {path}")
    final = observations[-1]
    if final["step"] != expected_step:
        raise RuntimeError(
            f"alignment contact observation is at step {final['step']}, "
            f"not final step {expected_step}"
        )

    selected_pairs = sorted({tuple(sorted(pair)) for pair in pairs})
    selected = set(selected_pairs)
    realized = sorted(selected & final["pairs"])
    unrealized = sorted(selected - final["pairs"])
    return {
        "observation_file": path.name,
        "observed_step": final["step"],
        "expected_step": expected_step,
        "selected_count": len(selected_pairs),
        "realized_count": len(realized),
        "unrealized_count": len(unrealized),
        "realized_pairs": [list(pair) for pair in realized],
        "unrealized_pairs": [list(pair) for pair in unrealized],
    }


def prepare_complex(folder, strands, settings):
    """Write the seed topology, configuration, traps, alignments and parameters."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    topology, configuration, pairs, assignments, box_size = build_complex_system(strands)
    topology_path = folder / "topology.top"
    initial_configuration = folder / "start.dat"
    trap_path = folder / "mutual_trap.txt"
    order_parameters_path = folder / "alignment_contacts.op"
    write_topology(topology, topology_path)
    write_configuration(initial_configuration, configuration, box_size)
    order_parameters_path.write_text(bond_op(pairs, "alignment_contacts"))
    trap_blocks = [
        "{\ntype = mutual_trap\n"
        f"particle = {left}\nref_particle = {right}\n"
        f"stiff = {settings.trap_stiffness}\nr0 = {settings.trap_r0}\n}}"
        for left, right in pairs
        for left, right in ((left, right), (right, left))
    ]
    trap_path.write_text("\n\n".join(trap_blocks) + "\n")
    seq_dep_path = copy_bundled_sequence_parameters(
        folder / "oxDNA2_sequence_dependent_parameters.txt",
    )
    schedule = annealing_schedule(
        settings.start_temperature_C, settings.end_temperature_C, settings.annealing_stages,
    )
    report = {
        "name": settings.name,
        "box_size": box_size,
        "restraint_count": len(pairs),
        "strand_pairs": [
            [item["strand_a_index"], item["strand_b_index"]]
            for item in assignments if item["selected"]
        ],
        "assignments": assignments,
    }
    write_json(folder / "alignment.json", report)
    write_json(folder / "annealing.json", {
        "temperatures_C": schedule,
        "steps_per_stage": settings.steps_per_stage,
        "annealing_stages": settings.annealing_stages,
        "start_temperature_C": settings.start_temperature_C,
        "end_temperature_C": settings.end_temperature_C,
    })
    return {
        "folder": folder,
        "topology_path": topology_path,
        "initial_configuration": initial_configuration,
        "trap_path": trap_path,
        "order_parameters_path": order_parameters_path,
        "seq_dep_path": seq_dep_path,
        "pairs": pairs,
        "assignments": assignments,
        "strand_pairs": report["strand_pairs"],
        "temperatures_C": schedule,
    }


def run_annealing(prepared, settings, executable, runner=None):
    """Run constant-temperature stages, restarting each from the prior last frame."""
    runner = run_oxdna if runner is None else runner
    folder = prepared["folder"]
    seq_dep_path = prepared["seq_dep_path"]
    previous_configuration = prepared["initial_configuration"]
    backend = _settings_value(settings, "md_backend")
    for stage_index, temperature_C in enumerate(prepared["temperatures_C"], start=1):
        stage = folder / f"stage_{stage_index:04d}"
        stage.mkdir(parents=True, exist_ok=False)
        start_configuration = stage / "start.dat"
        shutil.copyfile(previous_configuration, start_configuration)
        values = {
            "BACKEND": backend,
            "CUDA_BLOCK": "" if backend == "CPU" else (
                "backend_precision = mixed\nuse_edge = 1\nedge_n_forces = 1\n"
                "CUDA_list = verlet\nCUDA_sort_every = 0\n"
            ),
            "SEQ_DEP_KEY": "seq_dep_file",
            "SEQ_DEP_FILE": f"../{seq_dep_path.name}",
            "SALT": settings.salt_M,
            "T_C": f"{temperature_C:g}",
            "TOPOLOGY": "../topology.top",
            "CONF": "start.dat",
            "TRAP_FILE": "../mutual_trap.txt",
            "HB_OUTPUT_FILE": "alignment_contacts.dat",
            "HB_PRINT_INTERVAL": settings.steps_per_stage,
            "HB_ORDER_PARAMETERS_FILE": "../alignment_contacts.op",
            "STEPS": settings.steps_per_stage,
            "CONF_INTERVAL": settings.print_conf_interval,
            "REFRESH_VEL": 1 if stage_index == 1 else 0,
        }
        (stage / "input").write_text(fill_template("input_fusion.txt", values))
        write_json(stage / "stage.json", {
            "stage": stage_index,
            "temperature_C": temperature_C,
            "steps": settings.steps_per_stage,
            "refresh_vel": stage_index == 1,
        })
        code = runner(stage, executable)
        if code != 0:
            raise RuntimeError(f"oxDNA exited {code} during annealing stage {stage_index}")
        problems = log_problems(stage / "oxdna.log", seq_dep_path.name)
        if problems:
            raise RuntimeError(
                f"annealing stage {stage_index} failed validation: {'; '.join(problems)}",
            )
        final_configuration = stage / "last_conf.dat"
        if not final_configuration.is_file():
            raise RuntimeError(f"annealing stage {stage_index} did not write last_conf.dat")
        previous_configuration = final_configuration
    final_stage = folder / f"stage_{len(prepared['temperatures_C']):04d}"
    contact_report = summarize_alignment_contacts(
        final_stage / "alignment_contacts.dat",
        prepared["pairs"],
        settings.steps_per_stage,
    )
    prepared["contact_report"] = contact_report
    write_json(folder / "contact_report.json", contact_report)
    return previous_configuration