from importlib.resources import files
from pathlib import Path


OXDNA2_SEQUENCE_PARAMETERS = "oxDNA2_sequence_dependent_parameters.txt"
SEQ_DEP_KEY = "seq_dep_file"


def copy_bundled_sequence_parameters(destination):
    """Copy the packaged oxDNA2 sequence parameters to a local destination."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = files("oxdna").joinpath("data", OXDNA2_SEQUENCE_PARAMETERS)
    data = source.read_bytes()
    if not data:
        raise ValueError(f"bundled sequence-dependent parameter file is empty: {source}")
    destination.write_bytes(data)
    return destination