#!/usr/bin/env python
"""I.4  Binding energy between the two partners, split by term and by location.

Usage:  called with a system dict and RUN_FOLDER.
Reads:  all_pair_energies.dat (DNAnalysis), energy_split.dat, topology.top, prepare.json
Per frame: E_bind = sum over all pairs (i in partner A, j in partner B) of the pair energy, split into
  terms:      FENE ... DH (the backbone terms are zero between different strands)
  locations:  duplex  - sticky end A with sticky end B (incl. the first duplex base of B),
              nick A  - contacts of the 3' end of A's duplex partner (faces the 5' end of B),
              nick B  - contacts of the 3' end of B's duplex partner (faces sticky end A),
              other   - all remaining pairs between the partners.
Check:  the pair energies summed over all pairs reproduce energy_split.dat term by term.
Writes: bond_energy.csv (mean, sem, tau in frames), bond_energy_per_frame.csv, qc.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from oxdna.util.oxdna_io import read_topology, sticky_ids, mean_sem, write_json, TERMS


def read_pair_energies(path):
    """-> (pair rows with a frame column, steps of the frames)."""
    steps, sizes, count = [], [], 0
    with open(path) as f:
        for line in f:
            if line.startswith("#id1"):
                if steps:
                    sizes.append(count)
                steps.append(int(line.rsplit("=", 1)[1]))
                count = 0
            elif line.strip() and not line.startswith("#"):
                count += 1
    sizes.append(count)
    df = pd.read_csv(path, sep=r"\s+", comment="#", header=None, names=["i", "j"] + TERMS + ["total"])
    df["frame"] = np.repeat(np.arange(len(steps)), sizes)
    return df, np.array(steps)


def decompose_pair_energies(pe, steps, top, geo, energy_split_path=None):
    """Aggregate archived pair energies by partner, interaction term and location."""
    steps = np.asarray(steps, dtype=int)
    if not len(steps):
        raise ValueError("DNAnalysis did not report any saved frames")
    required = {"i", "j", "frame", *TERMS}
    if not required.issubset(pe.columns):
        raise ValueError(f"pair-energy data is missing columns: {sorted(required - set(pe.columns))}")
    if "partner_a_strands" not in geo or "partner_b_strands" not in geo:
        raise ValueError("prepare metadata does not contain partner strand assignments")

    i, j = pe["i"].to_numpy(dtype=int), pe["j"].to_numpy(dtype=int)
    strands = np.asarray(top["strand"], dtype=int)
    in_a = np.isin(strands, geo["partner_a_strands"])
    in_b = np.isin(strands, geo["partner_b_strands"])
    cross = (in_a[i] & in_b[j]) | (in_b[i] & in_a[j])

    def has(ids):
        ids = [] if ids is None else ids
        return np.isin(i, ids) | np.isin(j, ids)

    duplex = cross & has(geo.get("duplex_a_ids")) & has(geo.get("duplex_b_ids"))
    nick_a = cross & ~duplex & has(geo.get("duplex_a_3end"))
    nick_b = cross & ~duplex & ~nick_a & has(geo.get("duplex_b_3end"))
    other = cross & ~duplex & ~nick_a & ~nick_b

    def frame_sum(mask):
        return pe.loc[mask].groupby("frame")[TERMS].sum().reindex(range(len(steps)), fill_value=0.0)

    bind = frame_sum(cross)
    per_frame = pd.DataFrame({
        "step": steps,
        "E_bind": bind.sum(axis=1),
        **{f"E_bind {term}": bind[term] for term in TERMS if term not in ("FENE", "BEXC", "STCK")},
        **{f"E_bind {name}": frame_sum(mask).sum(axis=1) for name, mask in (
            ("duplex", duplex), ("nick A", nick_a), ("nick B", nick_b), ("other", other),
        )},
    })

    summary = []
    for column in per_frame.columns[1:]:
        values = per_frame[column].to_numpy(dtype=float)
        mean, sem, tau = mean_sem(values) if len(values) > 1 else (float(values[0]), 0.0, 1.0)
        summary.append({"quantity": column, "mean": mean, "sem": sem, "tau_frames": tau})

    problems, warnings = [], []
    deviation = float("nan")
    frames_compared = 0
    split_path = Path(energy_split_path) if energy_split_path is not None else None
    if split_path is None or not split_path.is_file() or not split_path.stat().st_size:
        warnings.append("energy_split.dat is missing or empty; pair-energy comparison was not performed")
    else:
        split_values = np.loadtxt(split_path, ndmin=2)
        if split_values.shape[1] < 1 + len(TERMS):
            warnings.append("energy_split.dat does not contain all interaction terms")
        else:
            split = pd.DataFrame(split_values[:, :1 + len(TERMS)], columns=["step"] + TERMS)
            split["step"] = split["step"].astype(int)
            split = split.drop_duplicates("step", keep="last").set_index("step")
            common = np.isin(steps, split.index)
            frames_compared = int(common.sum())
            if common.any():
                if frames_compared < len(steps):
                    warnings.append(
                        f"energy_split.dat has no same-step samples for {len(steps) - frames_compared} pair-energy frames"
                    )
                total = frame_sum(np.ones(len(pe), dtype=bool)).to_numpy() / len(strands)
                expected = split.loc[steps[common], TERMS].to_numpy()
                deviation = float(np.abs(total[common] - expected).max())
                if not deviation < 1e-3:
                    problems.append(
                        f"pair energies do not reproduce energy_split.dat (max deviation {deviation:.2e}, "
                        f"{frames_compared} frames compared)"
                    )
            else:
                warnings.append("energy_split.dat has no steps in common with the pair-energy frames")

    backbone_terms = pe.loc[cross, ["FENE", "BEXC", "STCK"]].to_numpy(dtype=float)
    backbone_cross = float(np.abs(backbone_terms).max()) if backbone_terms.size else 0.0
    qc = {
        "step": "fusion_decomposition",
        "status": "fail" if problems else "warn" if warnings else "ok",
        "problems": problems,
        "warnings": warnings,
        "frames": len(steps),
        "frames_compared": frames_compared,
        "max_deviation_from_energy_split": deviation,
        "backbone_terms_between_partners": backbone_cross,
    }
    return per_frame, summary, qc


def main(s, run):
    run = Path(run)
    if not (run / "all_pair_energies.dat").is_file():
        write_json(run / "qc.json", {"step": "decompose", "status": "fail",
                                     "problems": ["all_pair_energies.dat is missing"], "warnings": []})
        return 1
    top = read_topology(run / "topology.top")
    geo = json.loads((run / "prepare.json").read_text())
    a_ids, b_ids = sticky_ids(s, top)
    b_region = list(b_ids)
    b_strand = top["strands"][s["partner_b"]["sticky_strand"]]
    if len(b_strand) > len(b_region):
        b_region.append(b_strand[len(b_region)])
    geo.update({
        "partner_a_strands": s["partner_a"]["strands"],
        "partner_b_strands": s["partner_b"]["strands"],
        "duplex_a_ids": a_ids,
        "duplex_b_ids": b_region,
    })

    pe, steps = read_pair_energies(run / "all_pair_energies.dat")
    per_frame, rows, qc = decompose_pair_energies(pe, steps, top, geo, run / "energy_split.dat")
    table = pd.DataFrame(rows)
    table.to_csv(run / "bond_energy.csv", index=False)
    per_frame.to_csv(run / "bond_energy_per_frame.csv", index=False)

    qc["step"] = "decompose"
    write_json(run / "qc.json", qc)
    print(f"{s['name']}: {len(steps)} frames | E_bind {table.loc[0, 'mean']:.3f} +- {table.loc[0, 'sem']:.3f} | "
          f"check vs energy_split: max deviation {qc['max_deviation_from_energy_split']:.1e} "
          f"over {qc['frames_compared']} frames")
    return 1 if qc["problems"] else 0


if __name__ == "__main__":
    raise ValueError("decompose takes an OxdnaSystem dict, not a yaml path")
