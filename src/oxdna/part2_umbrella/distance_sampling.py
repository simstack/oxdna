"""Prepare and analyse COM-distance umbrella sampling windows for oxDNA."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from oxdna.util.oxdna_io import read_configuration, read_topology, write_configuration
from oxdna.util.sequence_parameters import OXDNA2_SEQUENCE_PARAMETERS, SEQ_DEP_KEY


def _minimum_image(vector, box):
    return vector - box * np.round(vector / box)


def _partner_particle_groups(topology, preparation):
    strands_a = [int(value) for value in preparation.get("partner_a_strands", [])]
    strands_b = [int(value) for value in preparation.get("partner_b_strands", [])]
    if not strands_a or not strands_b:
        raise ValueError("prepare.json must identify non-empty partner_a_strands and partner_b_strands")
    if len(set(strands_a)) != len(strands_a) or len(set(strands_b)) != len(strands_b):
        raise ValueError("partner strand lists cannot contain duplicates")
    if set(strands_a) & set(strands_b):
        raise ValueError("partner strand lists must be disjoint")
    known = set(topology["strands"])
    missing = (set(strands_a) | set(strands_b)) - known
    if missing:
        raise ValueError(f"partner strand ids are absent from topology: {sorted(missing)}")
    unassigned = known - set(strands_a) - set(strands_b)
    if unassigned:
        raise ValueError(f"topology contains strands not assigned to either partner: {sorted(unassigned)}")
    ids_a = np.concatenate([np.asarray(topology["strands"][strand], dtype=int) for strand in strands_a])
    ids_b = np.concatenate([np.asarray(topology["strands"][strand], dtype=int) for strand in strands_b])
    if len(ids_a) == 0 or len(ids_b) == 0:
        raise ValueError("both partners must contain at least one particle")
    return ids_a, ids_b, strands_a, strands_b


def _unwrap_strands(topology, configuration, box, strand_ids):
    coordinates = configuration[:, :3].copy()
    for strand_id in strand_ids:
        ids = topology["strands"][strand_id]
        for previous, current in zip(ids, ids[1:]):
            coordinates[current] = coordinates[previous] + _minimum_image(
                configuration[current, :3] - configuration[previous, :3], box
            )
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("configuration has non-finite particle coordinates")
    return coordinates


def _align_partner_strands(topology, coordinates, strand_ids, box):
    aligned = coordinates.copy()
    reference = None
    for strand_id in strand_ids:
        ids = topology["strands"][strand_id]
        center = aligned[ids].mean(axis=0)
        if reference is None:
            reference = center
        else:
            aligned[ids] += box * np.round((reference - center) / box)
    return aligned


def _unit(vector, message):
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError(message)
    return np.asarray(vector, dtype=float) / norm


def _helix_axis(topology, coordinates, box, preparation):
    pairs = preparation.get("designed_pairs") or []
    if len(pairs) < 2:
        raise ValueError("at least two designed pairs are required to estimate the fused helix axis")
    midpoints = []
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError(f"invalid designed pair in prepare.json: {pair!r}")
        left, right = (int(value) for value in pair)
        if not (0 <= left < len(coordinates) and 0 <= right < len(coordinates)):
            raise ValueError(f"designed pair particle index is outside the topology: {pair!r}")
        delta = _minimum_image(coordinates[right] - coordinates[left], box)
        midpoints.append(coordinates[left] + delta / 2)
    midpoints = np.asarray(midpoints, dtype=float)
    wrapped_midpoints = midpoints.copy()
    for index in range(1, len(midpoints)):
        midpoints[index] = midpoints[index - 1] + _minimum_image(
            wrapped_midpoints[index] - wrapped_midpoints[index - 1], box
        )
    centered = midpoints - midpoints.mean(axis=0)
    _, singular_values, vectors = np.linalg.svd(centered, full_matrices=False)
    if len(singular_values) == 0 or singular_values[0] < 1e-7:
        raise ValueError("cannot estimate a helix axis from degenerate designed-pair midpoints")
    if len(singular_values) > 1 and singular_values[0] < 1.05 * singular_values[1]:
        raise ValueError("designed-pair midpoints do not define a unique helix axis")
    return _unit(vectors[0], "cannot estimate a helix axis from degenerate designed-pair midpoints")


def geometry_from_fusion(topology, configuration, box, preparation):
    """Return unwrapped partner groups and the axis/perpendicular coordinates of a fused complex."""
    box = np.asarray(box, dtype=float)
    if box.shape != (3,) or not np.all(np.isfinite(box)) or np.any(box <= 0):
        raise ValueError("configuration box must contain three positive finite lengths")
    if configuration.ndim != 2 or configuration.shape[1] < 9 or len(configuration) != len(topology["base"]):
        raise ValueError("configuration particle count or shape does not match topology")
    ids_a, ids_b, strands_a, strands_b = _partner_particle_groups(topology, preparation)
    all_strands = strands_a + strands_b
    coordinates = _unwrap_strands(topology, configuration, box, all_strands)
    coordinates = _align_partner_strands(topology, coordinates, strands_a, box)
    coordinates = _align_partner_strands(topology, coordinates, strands_b, box)
    center_a = coordinates[ids_a].mean(axis=0)
    center_b = coordinates[ids_b].mean(axis=0)
    coordinates[ids_b] += box * np.round((center_a - center_b) / box)
    center_b = coordinates[ids_b].mean(axis=0)
    delta = center_b - center_a
    axis = _helix_axis(topology, coordinates, box, preparation)
    axial_component = float(delta @ axis)
    perpendicular = delta - axial_component * axis
    separation_direction = perpendicular - axis * float(perpendicular @ axis)
    if np.linalg.norm(separation_direction) < 1e-8:
        basis = np.eye(3)[int(np.argmin(np.abs(axis)))]
        separation_direction = np.cross(axis, basis)
    separation_direction = _unit(separation_direction, "cannot choose a perpendicular separation direction")
    return {
        "coordinates": coordinates,
        "ids_a": ids_a,
        "ids_b": ids_b,
        "axis": axis,
        "direction": separation_direction,
        "center_a": center_a,
        "center_b": center_b,
        "axial_component": axial_component,
        "perpendicular_component": float(perpendicular @ separation_direction),
        "initial_distance": float(np.linalg.norm(delta)),
    }


def separation_targets(initial_distance, max_separation, windows):
    """Equally spaced COM-distance targets including the fused and maximally separated states."""
    initial_distance, max_separation = float(initial_distance), float(max_separation)
    if windows < 2:
        raise ValueError("distance umbrella sampling requires at least two windows")
    if not np.isfinite(initial_distance) or initial_distance <= 0:
        raise ValueError("initial partner COM distance must be positive and finite")
    if not np.isfinite(max_separation) or max_separation <= initial_distance:
        raise ValueError(
            f"max_separation ({max_separation:g}) must exceed the fused COM distance ({initial_distance:g})"
        )
    return np.linspace(initial_distance, max_separation, int(windows))


def translated_window(configuration, geometry, target_distance, box_size):
    """Move the two partner groups equally and oppositely to reach a COM-distance target."""
    target_distance = float(target_distance)
    axial = float(geometry["axial_component"])
    if target_distance < abs(axial):
        raise ValueError("target COM distance is shorter than the fixed axial separation")
    target_perpendicular = float(np.sqrt(max(target_distance**2 - axial**2, 0.0)))
    shift = target_perpendicular - float(geometry["perpendicular_component"])
    moved = configuration.copy()
    moved[:, :3] = geometry["coordinates"]
    moved[geometry["ids_a"], :3] -= geometry["direction"] * shift / 2
    moved[geometry["ids_b"], :3] += geometry["direction"] * shift / 2
    center = moved[:, :3].mean(axis=0)
    moved[:, :3] += float(box_size) / 2 - center
    return moved


def sampling_box_size(box, maximum_configuration, maximum_distance):
    """Choose a cubic box that prevents the largest COM target from wrapping across PBC."""
    box = np.asarray(box, dtype=float)
    extent = float(np.ptp(maximum_configuration[:, :3], axis=0).max())
    return max(float(np.max(box)), extent + 10.0, 2 * float(maximum_distance) + 10.0)


def render_com_force(ids_a, ids_b, target_distance, spring_stiffness):
    """Render equal-and-opposite oxDNA COM springs with the requested effective stiffness."""
    if len(ids_a) == 0 or len(ids_b) == 0:
        raise ValueError("COM force particle groups cannot be empty")
    if not np.isfinite(spring_stiffness) or spring_stiffness <= 0:
        raise ValueError("spring stiffness must be positive and finite")
    if not np.isfinite(target_distance) or target_distance <= 0:
        raise ValueError("COM force target distance must be positive and finite")
    half_stiffness = float(spring_stiffness) / 2
    group_a = ",".join(str(int(value)) for value in ids_a)
    group_b = ",".join(str(int(value)) for value in ids_b)
    blocks = []
    for com_list, ref_list in ((group_a, group_b), (group_b, group_a)):
        blocks.append(
            "{\n"
            "type = COM\n"
            f"stiff = {half_stiffness:g}\n"
            f"r0 = {float(target_distance):g}\n"
            f"com_list = {com_list}\n"
            f"ref_list = {ref_list}\n"
            "}"
        )
    return "\n\n".join(blocks) + "\n"


def render_md_input(salt_M, temperature_C, seq_dep_name, seed, steps, equilibration_steps, print_conf_interval):
    """Render a CPU oxDNA MD input for one harmonic COM-distance window."""
    return (
        "#### CPU MD with a harmonic COM-distance restraint ####\n"
        "backend = CPU\n"
        "sim_type = MD\n"
        "verlet_skin = 0.2\n"
        "max_density_multiplier = 10\n"
        "max_io = 10000\n"
        "cells_auto_optimisation = false\n"
        "newtonian_steps = 103\n"
        "diff_coeff = 2.50\n"
        "thermostat = john\n"
        "dt = 0.003\n\n"
        "interaction_type = DNA2\n"
        "use_average_seq = false\n"
        f"{SEQ_DEP_KEY} = {seq_dep_name}\n"
        f"salt_concentration = {float(salt_M):g}\n"
        f"T = {float(temperature_C):g}C\n\n"
        "topology = topology.top\n"
        "conf_file = start.dat\n"
        "fix_diffusion = true\n"
        "external_forces = true\n"
        "external_forces_file = distance_spring.txt\n"
        f"seed = {int(seed)}\n"
        f"equilibration_steps = {int(equilibration_steps)}\n"
        f"steps = {int(steps)}\n"
        "trajectory_file = trajectory.dat\n"
        "energy_file = energy.dat\n"
        "lastconf_file = last_conf.dat\n"
        "refresh_vel = 1\n"
        "time_scale = linear\n"
        "restart_step_counter = true\n"
        f"print_conf_interval = {int(print_conf_interval)}\n"
        "print_energy_every = 1000\n"
    )


def prepare_sampling(fusion_folder, output_folder, settings, salt_M, temperature_C):
    """Build one CPU trajectory directory per distance target from the fused final frame."""
    fusion_folder, output_folder = Path(fusion_folder), Path(output_folder)
    preparation_path = fusion_folder / "prepare.json"
    topology_path = fusion_folder / "topology.top"
    configuration_path = fusion_folder / "last_conf.dat"
    sequence_path = fusion_folder / OXDNA2_SEQUENCE_PARAMETERS
    for required in (preparation_path, topology_path, configuration_path, sequence_path):
        if not required.is_file():
            raise FileNotFoundError(f"fusion score archive is missing {required.name}")
    preparation = json.loads(preparation_path.read_text())
    topology = read_topology(topology_path)
    box, configuration = read_configuration(configuration_path)
    geometry = geometry_from_fusion(topology, configuration, box, preparation)
    targets = separation_targets(geometry["initial_distance"], settings.max_separation, settings.windows)
    max_configuration = translated_window(configuration, geometry, targets[-1], 1.0)
    box_size = sampling_box_size(box, max_configuration, targets[-1])
    output_folder.mkdir(parents=True, exist_ok=True)
    for index, target in enumerate(targets, start=1):
        run = output_folder / f"run_{index}"
        run.mkdir(parents=True, exist_ok=True)
        (run / "topology.top").write_bytes(topology_path.read_bytes())
        window_configuration = translated_window(configuration, geometry, target, box_size)
        write_configuration(run / "start.dat", window_configuration, box_size)
        force = render_com_force(
            geometry["ids_a"], geometry["ids_b"], target, settings.spring_stiffness
        )
        (run / "distance_spring.txt").write_text(force)
        (run / OXDNA2_SEQUENCE_PARAMETERS).write_bytes(sequence_path.read_bytes())
        (run / "input").write_text(render_md_input(
            salt_M,
            temperature_C,
            OXDNA2_SEQUENCE_PARAMETERS,
            settings.seed + index,
            settings.steps,
            settings.equilibration_steps,
            settings.print_conf_interval,
        ))
        (run / "window.json").write_text(json.dumps({
            "window": index,
            "target_distance": float(target),
            "spring_stiffness": float(settings.spring_stiffness),
            "particles_a": geometry["ids_a"].tolist(),
            "particles_b": geometry["ids_b"].tolist(),
        }, indent=2) + "\n")
    metadata = {
        "initial_distance": geometry["initial_distance"],
        "max_separation": float(settings.max_separation),
        "targets": targets.tolist(),
        "spring_stiffness": float(settings.spring_stiffness),
        "temperature_C": float(temperature_C),
        "salt_M": float(salt_M),
        "box_size": box_size,
        "helix_axis": geometry["axis"].tolist(),
        "separation_direction": geometry["direction"].tolist(),
    }
    (output_folder / "sampling.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def read_trajectory(path, expected_particles):
    """Parse strict oxDNA text trajectories; reject incomplete or malformed frames."""
    frames, current = [], None

    def finish(frame):
        if frame is None:
            return
        if len(frame["headers"]) != 2 or not frame["headers"][0].startswith("b =") or not frame["headers"][1].startswith("E ="):
            raise ValueError(f"{path}: frame at time {frame['time']:g} has malformed b/E headers")
        if len(frame["particles"]) != expected_particles:
            raise ValueError(
                f"{path}: frame at time {frame['time']:g} has {len(frame['particles'])} particles; "
                f"expected {expected_particles}"
            )
        try:
            box = np.asarray([float(value) for value in frame["headers"][0].split("=", 1)[1].split()[:3]])
            configuration = np.asarray(frame["particles"], dtype=float)
        except (ValueError, IndexError) as exc:
            raise ValueError(f"{path}: frame at time {frame['time']:g} contains non-numeric data") from exc
        if box.shape != (3,) or not np.all(np.isfinite(box)) or np.any(box <= 0):
            raise ValueError(f"{path}: frame at time {frame['time']:g} has invalid box dimensions")
        if configuration.shape != (expected_particles, 15) or not np.all(np.isfinite(configuration)):
            raise ValueError(f"{path}: frame at time {frame['time']:g} has malformed particle records")
        energy = frame["headers"][1].split("=", 1)[1].split()
        if len(energy) < 3:
            raise ValueError(f"{path}: frame at time {frame['time']:g} has malformed energy header")
        try:
            energy_values = [float(value) for value in energy[:3]]
        except ValueError as exc:
            raise ValueError(f"{path}: frame at time {frame['time']:g} has non-numeric energy data") from exc
        if not np.all(np.isfinite(energy_values)):
            raise ValueError(f"{path}: frame at time {frame['time']:g} has non-finite energy data")
        frames.append((frame["time"], box, configuration))

    for line_number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("t ="):
            finish(current)
            try:
                time = float(stripped.split("=", 1)[1])
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid frame time") from exc
            if not np.isfinite(time):
                raise ValueError(f"{path}:{line_number}: non-finite frame time")
            current = {"time": time, "headers": [], "particles": []}
            continue
        if current is None:
            raise ValueError(f"{path}:{line_number}: trajectory data appears before the first frame")
        if len(current["headers"]) < 2:
            current["headers"].append(stripped)
            continue
        try:
            particle = [float(value) for value in stripped.split()]
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: malformed particle record") from exc
        current["particles"].append(particle)
    finish(current)
    if not frames:
        raise ValueError(f"{path}: trajectory contains no frames")
    return frames


def measure_com_distance(topology, configuration, box, ids_a, ids_b, strands_a, strands_b):
    """Measure minimum-image distance between unwrapped partner COMs in a saved frame."""
    coordinates = _unwrap_strands(topology, configuration, np.asarray(box), strands_a + strands_b)
    coordinates = _align_partner_strands(topology, coordinates, strands_a, np.asarray(box))
    coordinates = _align_partner_strands(topology, coordinates, strands_b, np.asarray(box))
    center_a = coordinates[ids_a].mean(axis=0)
    center_b = coordinates[ids_b].mean(axis=0)
    delta = _minimum_image(center_b - center_a, np.asarray(box))
    return float(np.linalg.norm(delta))


def _logsumexp(values, axis=None):
    maximum = np.max(values, axis=axis, keepdims=True)
    finite = np.isfinite(maximum)
    safe_maximum = np.where(finite, maximum, 0.0)
    summed = np.sum(np.exp(values - safe_maximum), axis=axis, keepdims=True)
    result = safe_maximum + np.log(summed)
    result = np.where(finite, result, -np.inf)
    if axis is not None:
        result = np.squeeze(result, axis=axis)
    return result


def _require_connected_windows(histograms):
    count = len(histograms)
    adjacency = [set() for _ in range(count)]
    for left in range(count):
        left_bins = histograms[left] > 0
        for right in range(left + 1, count):
            if np.any(left_bins & (histograms[right] > 0)):
                adjacency[left].add(right)
                adjacency[right].add(left)
    visited, stack = set(), [0]
    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        stack.extend(adjacency[current] - visited)
    if len(visited) != count:
        disconnected = sorted(set(range(count)) - visited)
        raise ValueError(
            "umbrella windows have disconnected histogram overlap; "
            f"unconnected window indices: {disconnected}"
        )


def wham(samples_by_window, targets, spring_stiffness, beta, bins=100, tolerance=1e-10, max_iterations=10000):
    """Reconstruct a 1D probability density and PMF from harmonic umbrella windows."""
    if len(samples_by_window) < 2 or len(samples_by_window) != len(targets):
        raise ValueError("WHAM requires one target for each of at least two umbrella windows")
    if bins < 2:
        raise ValueError("WHAM requires at least two histogram bins")
    samples = [np.asarray(values, dtype=float) for values in samples_by_window]
    if any(values.size == 0 or not np.all(np.isfinite(values)) for values in samples):
        raise ValueError("each WHAM window must contain finite samples")
    if not np.isfinite(spring_stiffness) or spring_stiffness <= 0 or not np.isfinite(beta) or beta <= 0:
        raise ValueError("spring stiffness and beta must be positive and finite")
    target_values = np.asarray(targets, dtype=float)
    if not np.all(np.isfinite(target_values)):
        raise ValueError("WHAM target distances must be finite")
    all_samples = np.concatenate(samples)
    lower, upper = float(all_samples.min()), float(all_samples.max())
    if upper <= lower:
        raise ValueError("WHAM samples have zero distance range")
    edges = np.linspace(lower, upper, int(bins) + 1)
    histograms = np.asarray([np.histogram(values, bins=edges)[0] for values in samples], dtype=float)
    observed = histograms.sum(axis=0) > 0
    if not np.any(observed):
        raise ValueError("WHAM histograms contain no observed bins")
    _require_connected_windows(histograms)
    centers = (edges[:-1] + edges[1:]) / 2
    bias = beta * 0.5 * float(spring_stiffness) * (centers[None, :] - target_values[:, None]) ** 2
    counts = histograms.sum(axis=1)
    free_offsets = np.zeros(len(samples), dtype=float)
    log_histogram_sum = np.full(int(bins), -np.inf)
    nonzero_counts = histograms.sum(axis=0) > 0
    log_histogram_sum[nonzero_counts] = np.log(histograms.sum(axis=0)[nonzero_counts])

    for _ in range(int(max_iterations)):
        log_denominator = _logsumexp(np.log(counts)[:, None] + free_offsets[:, None] - bias, axis=0)
        log_probability = log_histogram_sum - log_denominator
        log_probability -= _logsumexp(log_probability[observed])
        updated = -_logsumexp(log_probability[None, :] - bias, axis=1)
        updated -= updated[0]
        if np.max(np.abs(updated - free_offsets)) < tolerance:
            free_offsets = updated
            break
        free_offsets = updated
    else:
        raise ValueError(f"WHAM did not converge after {max_iterations} iterations")

    log_denominator = _logsumexp(np.log(counts)[:, None] + free_offsets[:, None] - bias, axis=0)
    log_probability = log_histogram_sum - log_denominator
    log_probability -= _logsumexp(log_probability[observed])
    probability = np.zeros(int(bins), dtype=float)
    probability[observed] = np.exp(log_probability[observed])
    free_energy = np.full(int(bins), np.nan, dtype=float)
    free_energy[observed] = -log_probability[observed]
    free_energy[observed] -= np.min(free_energy[observed])
    return {
        "edges": edges,
        "centers": centers,
        "probability": probability,
        "free_energy": free_energy,
        "histograms": histograms,
        "targets": target_values,
    }


def analyse_sampling(folder, settings, temperature_C, fusion_folder):
    """Collect all-frame distances and compute post-equilibration window densities and the PMF."""
    folder = Path(folder)
    sampling = json.loads((folder / "sampling.json").read_text())
    first_topology = read_topology(folder / "run_1" / "topology.top")
    preparation = json.loads((Path(fusion_folder) / "prepare.json").read_text())
    ids_a, ids_b, strands_a, strands_b = _partner_particle_groups(first_topology, preparation)
    raw_rows, all_by_window, production_by_window = [], [], []
    run_dirs = sorted(folder.glob("run_*"), key=lambda path: int(path.name.split("_")[1]))
    if len(run_dirs) != len(sampling["targets"]):
        raise ValueError("sampling run count does not match the recorded distance targets")
    for index, run in enumerate(run_dirs):
        frames = read_trajectory(run / "trajectory.dat", len(first_topology["base"]))
        distances = np.asarray([
            measure_com_distance(first_topology, frame, box, ids_a, ids_b, strands_a, strands_b)
            for _, box, frame in frames
        ], dtype=float)
        if len(distances) < 2:
            raise ValueError(f"{run.name}: at least two trajectory frames are required")
        discard = int(np.floor(len(distances) * float(settings.discard_fraction)))
        if discard >= len(distances) - 1:
            raise ValueError(f"{run.name}: discard_fraction leaves fewer than two samples")
        all_by_window.append(distances)
        production_by_window.append(distances[discard:])
        target = float(sampling["targets"][index])
        for frame_index, ((time, _, _), distance) in enumerate(zip(frames, distances)):
            raw_rows.append({
                "window": index + 1,
                "target_distance": target,
                "frame": frame_index,
                "time": time,
                "distance": float(distance),
                "phase": "discarded" if frame_index < discard else "sampled",
            })

    samples = np.concatenate(all_by_window)
    low, high = float(samples.min()), float(samples.max())
    if high <= low:
        raise ValueError("trajectory distances have zero range")
    edges = np.linspace(low, high, int(settings.histogram_bins) + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    density_data = []
    for index, values in enumerate(all_by_window):
        density, _ = np.histogram(values, bins=edges, density=True)
        for center, value in zip(centers, density):
            density_data.append({"window": index + 1, "distance": float(center), "density": float(value)})

    beta = 3000.0 / (273.15 + float(temperature_C))
    pmf = wham(
        production_by_window,
        sampling["targets"],
        settings.spring_stiffness,
        beta,
        bins=settings.histogram_bins,
    )
    raw_path = folder / "distances_all_frames.csv"
    density_path = folder / "observed_densities.csv"
    pmf_path = folder / "free_energy_surface.csv"
    pd.DataFrame(raw_rows).to_csv(raw_path, index=False)
    pd.DataFrame(density_data).to_csv(density_path, index=False)
    pd.DataFrame({
        "distance": pmf["centers"],
        "probability_density": pmf["probability"] / np.diff(pmf["edges"]),
        "free_energy_kT": pmf["free_energy"],
    }).to_csv(pmf_path, index=False)
    return {
        "all_frames": raw_rows,
        "density": density_data,
        "pmf": pmf,
        "distance_file": raw_path,
        "density_file": density_path,
        "pmf_file": pmf_path,
        "frame_count": len(raw_rows),
        "sampled_frame_count": sum(len(values) for values in production_by_window),
    }