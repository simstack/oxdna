"""Write an open, unrelaxed triangular oxDNA seed and its taxcoxDNA PDB conversion.

Sequences are supplied in 5' to 3' order. The original A-B (5 bp), A-C (5 bp),
and B-C (9 bp) contacts are retained. Six A and seven C unpaired bases extend the
linkers between contacts so the triangle can be laid out at a larger scale. The
structure is a starting geometry, not an equilibrated or covalently closed triangle.
"""

import argparse
import math
from pathlib import Path
import subprocess
import sys

import numpy as np


SEQUENCES = {
    "A": "ATATATGATCGACGCGC",
    "B": "TATATACACACACA",
    "C": "GCGCGCATCGATGTGTGTGTGT",
}
BASE_RISE = 0.3897628551303122
HELIX_TWIST = 2.0 * math.pi / 10.5
TRIANGLE_SIDE = 6.0
CM_OFFSET = 0.6
BACKBONE_A1 = -0.34
BACKBONE_A2 = 0.3408
BACKBONE_BOND = 0.7525
FENE_LIMIT = 1.0025
COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}
TACOXDNA_PDB_CONVERTER = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "taxcoxDNA"
    / "util"
    / "tacoxDNA"
    / "src"
    / "oxDNA_PDB.py"
)
PDB_CLASH_CUTOFF = 2.0


def _unit(vector):
    length = float(np.linalg.norm(vector))
    if length <= 1e-12:
        raise ValueError("cannot normalize a zero-length vector")
    return vector / length


def _path_tangents(points):
    tangents = np.empty_like(points)
    tangents[0] = _unit(points[1] - points[0])
    tangents[-1] = _unit(points[-1] - points[-2])
    for index in range(1, len(points) - 1):
        tangents[index] = _unit(points[index + 1] - points[index - 1])
    return tangents


def _radial(tangent, phase, normal):
    around = _unit(np.cross(tangent, normal))
    return math.cos(phase) * normal + math.sin(phase) * around


def _radials(tangents, phases, normal):
    return np.array([_radial(tangent, phase, normal) for tangent, phase in zip(tangents, phases)])


def _backbone_site(nucleotide):
    position = nucleotide["position"]
    a1 = nucleotide["a1"]
    a3 = nucleotide["a3"]
    return position + BACKBONE_A1 * a1 + BACKBONE_A2 * np.cross(a3, a1)


def _assign_pair_domain(nucleotides, strand_a, indices_a, strand_b, indices_b, points, tangents, radials):
    for offset, (point, tangent, radial) in enumerate(zip(points, tangents, radials)):
        index_a = indices_a[offset]
        index_b = indices_b[len(indices_b) - 1 - offset]
        base_a = SEQUENCES[strand_a][index_a]
        base_b = SEQUENCES[strand_b][index_b]
        if COMPLEMENT[base_a] != base_b:
            raise ValueError(f"non-complementary contact: {strand_a}[{index_a}] / {strand_b}[{index_b}]")
        nucleotides[strand_a][index_a] = {
            "position": point - CM_OFFSET * radial,
            "a1": radial,
            "a3": tangent,
        }
        nucleotides[strand_b][index_b] = {
            "position": point + CM_OFFSET * radial,
            "a1": -radial,
            "a3": -tangent,
        }


def _arc_points(start, end, count, arc_direction):
    difference = end - start
    chord = float(np.linalg.norm(difference))
    segment_count = count - 1
    arc_length = segment_count * BACKBONE_BOND
    if chord <= 1e-12 or chord >= arc_length:
        raise ValueError(f"linker needs more residues to span {chord:.3f} nm")

    direction = difference / chord
    perpendicular = arc_direction - np.dot(arc_direction, direction) * direction
    perpendicular = _unit(perpendicular)
    ratio = chord / arc_length
    low, high = 0.0, 2.0 * math.pi
    for _ in range(60):
        angle = 0.5 * (low + high)
        sinc = math.sin(0.5 * angle) / (0.5 * angle)
        if sinc > ratio:
            low = angle
        else:
            high = angle
    angle = 0.5 * (low + high)
    radius = arc_length / angle
    half_angle = 0.5 * angle
    center = 0.5 * (start + end) - perpendicular * radius * math.cos(half_angle)
    points = []
    for index in range(count):
        progress = index / segment_count
        radial_angle = math.pi / 2.0 + half_angle - progress * angle
        points.append(
            center + radius * (math.cos(radial_angle) * direction + math.sin(radial_angle) * perpendicular)
        )
    return np.array(points)


def _add_linker(nucleotides, strand, linker_indices, left_index, right_index, loop_direction):
    left = _backbone_site(nucleotides[strand][left_index])
    right = _backbone_site(nucleotides[strand][right_index])
    sites = _arc_points(left, right, len(linker_indices) + 2, loop_direction)
    normal = np.array([0.0, 0.0, 1.0])
    for offset, index in enumerate(linker_indices, start=1):
        tangent = _unit(sites[offset + 1] - sites[offset - 1])
        a1 = normal - np.dot(normal, tangent) * tangent
        if np.linalg.norm(a1) <= 1e-12:
            a1 = np.array([1.0, 0.0, 0.0]) - tangent[0] * tangent
        a1 = _unit(a1)
        position = sites[offset] - BACKBONE_A1 * a1 - BACKBONE_A2 * np.cross(tangent, a1)
        nucleotides[strand][index] = {"position": position, "a1": a1, "a3": tangent}


def _phase_for_radial(tangent, radial, normal):
    projected = _unit(radial - np.dot(radial, tangent) * tangent)
    around = _unit(np.cross(tangent, normal))
    return math.atan2(float(np.dot(projected, around)), float(np.dot(projected, normal)))


def build_triangle():
    """Return nucleotide records and the vertices of a 6 nm equilateral outline."""
    side = TRIANGLE_SIDE
    height = math.sqrt(3.0) * side / 2.0
    h1 = np.array([0.0, 0.0, 0.0])
    h2 = np.array([side, 0.0, 0.0])
    h3 = np.array([0.5 * side, height, 0.0])
    normal = np.array([0.0, 0.0, 1.0])

    tangent_ab = _unit(h1 - h2)
    tangent_ac = _unit(h3 - h1)
    tangent_bc = _unit(h3 - h2)
    points_ab = h2 + np.arange(5)[:, None] * BASE_RISE * tangent_ab
    points_ac = h1 + np.arange(5)[:, None] * BASE_RISE * tangent_ac
    points_bc = h2 + np.arange(9)[:, None] * BASE_RISE * tangent_bc
    tangents_ab = _path_tangents(points_ab)
    tangents_ac = _path_tangents(points_ac)
    tangents_bc = _path_tangents(points_bc)

    phases_ab = np.arange(5) * HELIX_TWIST
    radials_ab = _radials(tangents_ab, phases_ab, normal)
    phases_ac = np.arange(5) * HELIX_TWIST
    radials_ac = _radials(tangents_ac, phases_ac, normal)

    nucleotides = {name: [None] * len(sequence) for name, sequence in SEQUENCES.items()}
    _assign_pair_domain(
        nucleotides, "A", list(range(0, 5)), "B", list(range(0, 5)),
        points_ab, tangents_ab, radials_ab,
    )
    _assign_pair_domain(
        nucleotides, "A", list(range(12, 17)), "C", list(range(0, 5)),
        points_ac, tangents_ac, radials_ac,
    )

    # Keep B's two straight duplexes adjacent without placing their bases on top
    # of each other; the small axial offset is solved from the backbone FENE bond.
    desired_b5_radial = -radials_ab[0]
    phases_bc = _phase_for_radial(tangents_bc[0], desired_b5_radial, normal) + np.arange(9) * HELIX_TWIST
    radials_bc = _radials(tangents_bc, phases_bc, normal)
    b4_site = _backbone_site(nucleotides["B"][4])
    b5_at_origin = {
        "position": points_bc[0] - CM_OFFSET * radials_bc[0],
        "a1": radials_bc[0],
        "a3": tangents_bc[0],
    }
    b5_site = _backbone_site(b5_at_origin)
    displacement = b5_site - b4_site
    projection = float(np.dot(displacement, tangent_bc))
    discriminant = projection**2 + BACKBONE_BOND**2 - float(np.dot(displacement, displacement))
    if discriminant <= 0.0:
        raise ValueError("could not place the B-C duplex at a valid backbone junction")
    junction_offset = -projection + math.sqrt(discriminant)
    points_bc += junction_offset * tangent_bc
    _assign_pair_domain(
        nucleotides, "B", list(range(5, 14)), "C", list(range(13, 22)),
        points_bc, tangents_bc, radials_bc,
    )

    _add_linker(nucleotides, "A", list(range(5, 12)), 4, 12, normal)
    _add_linker(nucleotides, "C", list(range(5, 13)), 4, 13, -normal)
    if any(nucleotide is None for strand in nucleotides.values() for nucleotide in strand):
        raise ValueError("some nucleotides were not assigned coordinates")

    return nucleotides, (h1, h2, h3)


def _write_oxdna(output_dir, stem):
    nucleotides, _vertices = build_triangle()
    output_dir.mkdir(parents=True, exist_ok=True)
    topology_path = output_dir / f"{stem}.top"
    configuration_path = output_dir / f"{stem}.oxdna"

    topology_rows = []
    configuration_rows = []
    global_index = 0
    for strand_id, strand_name in enumerate(("A", "B", "C"), start=1):
        sequence = SEQUENCES[strand_name]
        strand_records = nucleotides[strand_name]
        # The bundled Lorenzo writer emits each strand in 3' -> 5' order.
        for sequence_index in range(len(sequence) - 1, -1, -1):
            base = sequence[sequence_index]
            n3 = global_index - 1 if sequence_index < len(sequence) - 1 else -1
            n5 = global_index + 1 if sequence_index > 0 else -1
            topology_rows.append(f"{strand_id} {base} {n3} {n5}")
            nucleotide = strand_records[sequence_index]
            values = np.concatenate((nucleotide["position"], nucleotide["a1"], nucleotide["a3"], np.zeros(6)))
            configuration_rows.append(" ".join(f"{value:.9f}" for value in values))
            global_index += 1

    topology_path.write_text(f"{global_index} 3\n" + "\n".join(topology_rows) + "\n", encoding="utf-8")
    configuration_path.write_text(
        "t = 0\nb = 20 20 20\nE = 0 0 0\n" + "\n".join(configuration_rows) + "\n",
        encoding="utf-8",
    )
    return topology_path, configuration_path


def _convert_to_pdb(topology_path, configuration_path):
    command = [
        sys.executable,
        str(TACOXDNA_PDB_CONVERTER),
        str(topology_path),
        str(configuration_path),
        "53",
        "--hydrogens=false",
        "--uniform-residue-names",
    ]
    result = subprocess.run(
        command,
        cwd=configuration_path.parent,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip() or str(result.returncode)
        raise RuntimeError(f"taxcoxDNA oxDNA-to-PDB conversion failed: {message}")
    pdb_path = Path(f"{configuration_path}.pdb")
    if not pdb_path.is_file() or pdb_path.stat().st_size == 0:
        raise RuntimeError("taxcoxDNA oxDNA-to-PDB conversion did not create a non-empty PDB")
    return pdb_path


def find_base_clashes(pdb_path, cutoff_angstrom=PDB_CLASH_CUTOFF):
    """Return the closest heavy-atom base contact for each residue pair below cutoff."""
    residues = {}
    for line in pdb_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("ATOM"):
            continue
        atom_name = line[12:16].strip()
        if "'" in atom_name or "P" in atom_name or atom_name.startswith("H"):
            continue
        residue_id = (line[21:22], line[22:26].strip(), line[17:20].strip())
        position = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        residues.setdefault(residue_id, []).append((atom_name, position))

    residue_items = list(residues.items())
    clashes = []
    for first_index, (first_id, first_atoms) in enumerate(residue_items):
        first_positions = np.array([atom[1] for atom in first_atoms])
        for second_id, second_atoms in residue_items[first_index + 1:]:
            second_positions = np.array([atom[1] for atom in second_atoms])
            distances = np.linalg.norm(first_positions[:, None, :] - second_positions[None, :, :], axis=2)
            atom_i, atom_j = np.unravel_index(int(np.argmin(distances)), distances.shape)
            distance = float(distances[atom_i, atom_j])
            if distance < cutoff_angstrom:
                clashes.append(
                    (
                        distance,
                        first_id,
                        first_atoms[atom_i][0],
                        second_id,
                        second_atoms[atom_j][0],
                    )
                )
    return sorted(clashes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("."), help="directory for the oxDNA files")
    parser.add_argument("--stem", default="dna_triangle", help="basename for the .top and .oxdna files")
    args = parser.parse_args(argv)
    topology_path, configuration_path = _write_oxdna(args.output_dir, args.stem)
    pdb_path = _convert_to_pdb(topology_path, configuration_path)
    clashes = find_base_clashes(pdb_path)
    print(f"Wrote {topology_path}, {configuration_path}, and {pdb_path}")
    print("Unrelaxed open triangular seed; sequence order is 5' -> 3'.")
    print(f"Base-atom clashes below {PDB_CLASH_CUTOFF:.1f} A: {len(clashes)}")
    for distance, first_id, first_atom, second_id, second_atom in clashes:
        print(
            f"  {first_id[0]}:{first_id[1]}:{first_id[2]} {first_atom} - "
            f"{second_id[0]}:{second_id[1]}:{second_id[2]} {second_atom}: {distance:.2f} A"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())