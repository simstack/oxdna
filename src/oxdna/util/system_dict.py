import copy
from pathlib import Path

_PARTNER_KEYS = ("strands", "sticky_strand", "other_sticky_strands", "sticky_sequence")
_FUSION_MD_KEYS = (
    "md_backend",
    "fusion_temperature_C",
    "fusion_steps",
    "trap_stiffness",
    "trap_r0",
    "print_conf_interval",
)
_PRODUCTION_MD_KEYS = (
    "md_backend",
    "box",
    "equilibration_steps",
    "steps",
    "print_conf_interval",
    "print_every",
    "discard_fraction",
)
_FRAGMENT_KEYS = (
    "duplex_bp_a",
    "duplex_bp_b",
    "box",
    "contact_distance",
    "initial_weights",
    "seed",
    "round_steps",
    "round_replicas",
    "round_equilibration_steps",
    "print_every",
    "extrapolate_from_C",
    "extrapolate_to_C",
    "extrapolate_step_C",
)
_PRODUCTION_UMBRELLA_KEYS = (
    "seed",
    "production_steps",
    "production_replicas",
    "round_equilibration_steps",
    "print_every",
    "extrapolate_from_C",
    "extrapolate_to_C",
    "extrapolate_step_C",
)
_ANALYSIS_KEYS = ("box", "target_fractions", "far_from_simulation_C")
_WEIGHT_KEYS = ("unbound_far", "unbound_near", "bound")


def _missing(mapping, keys, label):
    if not isinstance(mapping, dict):
        raise ValueError(f"{label} must be a dict, got {type(mapping).__name__}")
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ValueError(f"{label} is missing {missing}")


def _take(mapping, keys, label):
    _missing(mapping, keys, label)
    return {key: copy.deepcopy(mapping[key]) for key in keys}


def _partners(system):
    for label in ("partner_a", "partner_b"):
        _missing(system[label], _PARTNER_KEYS, label)
        sequence = system[label]["sticky_sequence"]
        if not isinstance(sequence, str) or sequence == "" or sequence != sequence.upper():
            raise ValueError(f"{label}.sticky_sequence must be a non-empty uppercase DNA sequence")
    if len(system["partner_a"]["sticky_sequence"]) < len(system["partner_b"]["sticky_sequence"]):
        raise ValueError("partner_a must carry the longer (or equally long) sticky end")


def _backend(md):
    backend = md["md_backend"]
    if backend not in ("CPU", "CUDA"):
        raise ValueError(f"md_backend must be CPU or CUDA, got {backend!r}")


def _stop_flag(system):
    if not isinstance(system["stop_on_qc_fail"], bool):
        raise ValueError("stop_on_qc_fail must be a bool")


def _bind_files(system, directory):
    system["oxdna"] = {
        "seq_dep_key": system["seq_dep_key"],
        "seq_dep_file": system["seq_dep_file"],
    }
    system["_dir"] = Path(directory)
    return system


def _extrapolate(umbrella):
    umbrella["extrapolate_C"] = [
        umbrella["extrapolate_from_C"],
        umbrella["extrapolate_to_C"],
        umbrella["extrapolate_step_C"],
    ]


def fusion_dict(settings, directory):
    """Script dict for mutual-trap fusion. Umbrella and production fields are not accepted here."""
    system = _take(settings, (
        "name", "structure", "partner_a", "partner_b", "salt_M",
        "seq_dep_key", "seq_dep_file", "stop_on_qc_fail",
    ), "fusion")
    _missing(system["structure"], ("topology", "configuration"), "structure")
    for label in ("partner_a", "partner_b"):
        _missing(system[label], ("strands",), label)
        strands = system[label]["strands"]
        if not isinstance(strands, list) or strands == [] or any(type(item) is not int for item in strands):
            raise ValueError(f"{label}.strands must be a non-empty list of strand ids")
        system[label] = {"strands": list(strands)}
    overlap = set(system["partner_a"]["strands"]) & set(system["partner_b"]["strands"])
    if overlap:
        raise ValueError(f"partner strand lists overlap: {sorted(overlap)}")
    _stop_flag(system)
    _missing(settings, ("md",), "fusion")
    system["md"] = _take(settings["md"], _FUSION_MD_KEYS, "md")
    _backend(system["md"])
    return _bind_files(system, directory)


def production_dict(settings, directory):
    """Script dict for production MD. The fused configuration is a separate file."""
    system = _take(settings, (
        "name", "structure", "partner_a", "partner_b", "salt_M", "temperature_C",
        "seq_dep_key", "seq_dep_file", "stop_on_qc_fail",
    ), "production")
    _missing(system["structure"], ("topology",), "structure")
    _partners(system)
    _stop_flag(system)
    _missing(settings, ("md",), "production")
    system["md"] = _take(settings["md"], _PRODUCTION_MD_KEYS, "md")
    _backend(system["md"])
    return _bind_files(system, directory)


def pair_energy_dict(settings, directory):
    """Script dict for DNAnalysis. The trajectory and topology are already in the run folder."""
    system = _take(settings, (
        "name", "partner_a", "partner_b", "salt_M", "temperature_C",
        "seq_dep_key", "seq_dep_file", "stop_on_qc_fail", "discard_fraction",
    ), "pair energies")
    _partners(system)
    _stop_flag(system)
    system["md"] = {"discard_fraction": system.pop("discard_fraction")}
    return _bind_files(system, directory)


def fragment_dict(settings, directory):
    """Script dict for the fragment and the first VMMC-round inputs."""
    system = _take(settings, (
        "name", "structure", "partner_a", "partner_b", "salt_M", "temperature_C",
        "seq_dep_key", "seq_dep_file", "stop_on_qc_fail",
    ), "fragment")
    _missing(system["structure"], ("topology",), "structure")
    _partners(system)
    _stop_flag(system)
    _missing(settings, ("umbrella",), "fragment")
    umbrella = _take(settings["umbrella"], _FRAGMENT_KEYS, "umbrella")
    _missing(umbrella["initial_weights"], _WEIGHT_KEYS, "initial_weights")
    _extrapolate(umbrella)
    system["umbrella"] = umbrella
    return _bind_files(system, directory)


def umbrella_production_dict(settings, directory):
    """Script dict for production VMMC. Weights are taken from the tuning folder."""
    system = _take(settings, (
        "name", "salt_M", "temperature_C", "seq_dep_key", "seq_dep_file", "stop_on_qc_fail",
    ), "umbrella production")
    _stop_flag(system)
    _missing(settings, ("umbrella",), "umbrella production")
    umbrella = _take(settings["umbrella"], _PRODUCTION_UMBRELLA_KEYS, "umbrella")
    _extrapolate(umbrella)
    system["umbrella"] = umbrella
    return _bind_files(system, directory)


def umbrella_analysis_dict(settings, directory):
    """Script dict for the bound-fraction and melting-temperature analysis."""
    system = _take(settings, (
        "name", "salt_M", "temperature_C", "concentration_M", "seq_dep_file", "stop_on_qc_fail",
    ), "umbrella analysis")
    _stop_flag(system)
    _missing(settings, ("umbrella",), "umbrella analysis")
    system["umbrella"] = _take(settings["umbrella"], _ANALYSIS_KEYS, "umbrella")
    system["_dir"] = Path(directory)
    return system


def _backend_value(value):
    return value.value if hasattr(value, "value") else value


def _partner_from_model(value):
    return {
        "strands": list(value.strands),
        "sticky_strand": value.sticky_strand,
        "other_sticky_strands": list(value.other_sticky_strands),
        "sticky_sequence": value.sticky_sequence,
    }


def _stage(model, folder, fields):
    folder.mkdir(parents=True, exist_ok=True)
    names = {}
    for field in fields:
        path = getattr(model, field).get(local_dir=folder)
        names[field] = path.name
    return names


def file_name(stack, label):
    if not stack.name:
        raise ValueError(f"{label} has no file name")
    return stack.name


def materialize_fusion(model, folder, job_name):
    if not isinstance(job_name, str) or job_name == "":
        raise ValueError("fuse requires the job custom_name")
    names = _stage(model, folder, ("topology", "configuration", "seq_dep_file"))
    return fusion_dict({
        "name": job_name,
        "structure": {"topology": names["topology"], "configuration": names["configuration"]},
        "partner_a": {"strands": list(model.strands_a)},
        "partner_b": {"strands": list(model.strands_b)},
        "salt_M": model.salt_M,
        "seq_dep_key": model.seq_dep_key,
        "seq_dep_file": names["seq_dep_file"],
        "stop_on_qc_fail": model.stop_on_qc_fail,
        "md": {
            "md_backend": _backend_value(model.md_backend),
            "fusion_temperature_C": model.fusion_temperature_C,
            "fusion_steps": model.fusion_steps,
            "trap_stiffness": model.trap_stiffness,
            "trap_r0": model.trap_r0,
            "print_conf_interval": model.print_conf_interval,
        },
    }, folder)


def materialize_production(model, folder):
    names = _stage(model, folder, ("topology", "seq_dep_file"))
    return production_dict({
        "name": model.name,
        "structure": {"topology": names["topology"]},
        "partner_a": _partner_from_model(model.partner_a),
        "partner_b": _partner_from_model(model.partner_b),
        "salt_M": model.salt_M,
        "temperature_C": model.temperature_C,
        "seq_dep_key": model.seq_dep_key,
        "seq_dep_file": names["seq_dep_file"],
        "stop_on_qc_fail": model.stop_on_qc_fail,
        "md": {
            "md_backend": _backend_value(model.md_backend),
            "box": model.box,
            "equilibration_steps": model.equilibration_steps,
            "steps": model.steps,
            "print_conf_interval": model.print_conf_interval,
            "print_every": model.print_every,
            "discard_fraction": model.discard_fraction,
        },
    }, folder)


def materialize_pair_energies(model, folder):
    names = _stage(model, folder, ("seq_dep_file",))
    return pair_energy_dict({
        "name": model.name,
        "partner_a": _partner_from_model(model.partner_a),
        "partner_b": _partner_from_model(model.partner_b),
        "salt_M": model.salt_M,
        "temperature_C": model.temperature_C,
        "seq_dep_key": model.seq_dep_key,
        "seq_dep_file": names["seq_dep_file"],
        "stop_on_qc_fail": model.stop_on_qc_fail,
        "discard_fraction": model.discard_fraction,
    }, folder)


def materialize_fragment(model, folder):
    names = _stage(model, folder, ("topology", "seq_dep_file"))
    weights = model.initial_weights
    return fragment_dict({
        "name": model.name,
        "structure": {"topology": names["topology"]},
        "partner_a": _partner_from_model(model.partner_a),
        "partner_b": _partner_from_model(model.partner_b),
        "salt_M": model.salt_M,
        "temperature_C": model.temperature_C,
        "seq_dep_key": model.seq_dep_key,
        "seq_dep_file": names["seq_dep_file"],
        "stop_on_qc_fail": model.stop_on_qc_fail,
        "umbrella": {
            "duplex_bp_a": model.duplex_bp_a,
            "duplex_bp_b": model.duplex_bp_b,
            "box": model.box,
            "contact_distance": model.contact_distance,
            "initial_weights": {
                "unbound_far": weights.unbound_far,
                "unbound_near": weights.unbound_near,
                "bound": list(weights.bound),
            },
            "seed": model.seed,
            "round_steps": model.round_steps,
            "round_replicas": model.round_replicas,
            "round_equilibration_steps": model.round_equilibration_steps,
            "print_every": model.print_every,
            "extrapolate_from_C": model.extrapolate_from_C,
            "extrapolate_to_C": model.extrapolate_to_C,
            "extrapolate_step_C": model.extrapolate_step_C,
        },
    }, folder)


def materialize_umbrella_production(model, folder):
    names = _stage(model, folder, ("seq_dep_file",))
    return umbrella_production_dict({
        "name": model.name,
        "salt_M": model.salt_M,
        "temperature_C": model.temperature_C,
        "seq_dep_key": model.seq_dep_key,
        "seq_dep_file": names["seq_dep_file"],
        "stop_on_qc_fail": model.stop_on_qc_fail,
        "umbrella": {
            "seed": model.seed,
            "production_steps": model.production_steps,
            "production_replicas": model.production_replicas,
            "round_equilibration_steps": model.round_equilibration_steps,
            "print_every": model.print_every,
            "extrapolate_from_C": model.extrapolate_from_C,
            "extrapolate_to_C": model.extrapolate_to_C,
            "extrapolate_step_C": model.extrapolate_step_C,
        },
    }, folder)


def materialize_umbrella_analysis(model, folder):
    return umbrella_analysis_dict({
        "name": model.name,
        "salt_M": model.salt_M,
        "temperature_C": model.temperature_C,
        "concentration_M": model.concentration_M,
        "seq_dep_file": file_name(model.seq_dep_file, "seq_dep_file"),
        "stop_on_qc_fail": model.stop_on_qc_fail,
        "umbrella": {
            "box": model.box,
            "target_fractions": list(model.target_fractions),
            "far_from_simulation_C": model.far_from_simulation_C,
        },
    }, folder)
