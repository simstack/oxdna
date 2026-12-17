from copy import deepcopy
from pathlib import Path
from Bio.PDB import PDBParser
from Bio.PDB.Model import Model
from Bio.PDB.Structure import Structure
from simstack.core.context import context
from simstack.core.node import node
from simstack.core.simstack_result import SimstackResult

from oxdna.models import StructureRecord
from oxdna.util.biopython_structure import save_structure

from taxcoxDNA.models.converters import (
    CadnanoToOxdnaInput,
    CandoToOxdnaInput,
    LammpsToOxdnaInput,
    OxdnaToLammpsInput,
    OxdnaToPdbInput,
    PdbToOxdnaInput,
    RpolyToOxdnaInput,
    ScadnanoToOxdnaInput,
    TacoConversionResult,
    TiamatToOxdnaInput,
    VhelixToOxdnaInput,
    XYZToOxdnaInput,
)
from taxcoxDNA.util.conversion import run_conversion


def build_xyz_arguments(options, inputs):
    arguments = [str(inputs["centerline"])]
    arguments.append("--closed" if options.closed else "--open")
    arguments.append("--dsDNA" if options.double_stranded else "--ssDNA")
    if options.nicked:
        arguments.append("--nicked")
    arguments.extend(["--supercoiling", str(options.supercoiling_density), "--writhe", str(options.writhe)])
    if options.seed is not None:
        arguments.extend(["--seed", str(options.seed)])
    if options.use_sequence:
        arguments.extend(["--sequence", str(inputs["sequence"])])
    return arguments


def build_oxdna_to_lammps_arguments(_options, inputs):
    return [str(inputs["topology"]), str(inputs["configuration"])]


def build_lammps_to_oxdna_arguments(options, inputs):
    arguments = [str(inputs["data_file"])]
    if options.use_trajectory:
        arguments.append(str(inputs["trajectory"]))
    return arguments


def build_oxdna_to_pdb_arguments(options, inputs):
    arguments = [str(inputs["topology"]), str(inputs["configuration"]), options.direction]
    arguments.extend(["--hydrogens", "true" if options.hydrogens else "false"])
    if options.uniform_residue_names:
        arguments.append("--uniform-residue-names")
    if options.one_file_per_strand:
        arguments.append("--one-file-per-strand")
    if options.use_rmsf_file:
        arguments.extend(["--rmsf-file", str(inputs["rmsf_file"])])
    return arguments


def build_pdb_to_oxdna_arguments(options, inputs):
    arguments = [str(inputs["pdb"]), options.direction]
    if options.models_as_strands:
        arguments.append("--models-as-strands")
    return arguments


def build_cadnano_to_oxdna_arguments(options, inputs):
    arguments = [str(inputs["design"]), options.lattice]
    if options.seed is not None:
        arguments.extend(["--seed", str(options.seed)])
    if options.box is not None:
        arguments.extend(["--box", str(options.box)])
    if options.use_sequence:
        arguments.extend(["--sequence", str(inputs["sequence"])])
    if options.print_virt2nuc:
        arguments.append("--print-virt2nuc")
    if options.print_oxview:
        arguments.append("--print-oxview")
    return arguments


def build_cando_to_oxdna_arguments(options, inputs):
    arguments = [str(inputs["cando"]), "--box", str(options.box)]
    if options.print_force_file:
        arguments.append("--print-force-file")
    return arguments


def build_tiamat_to_oxdna_arguments(options, inputs):
    arguments = [
        str(inputs["tiamat"]),
        "--molecule", options.molecule,
        "--tiamat-version", str(options.tiamat_version),
        "--default-base", str(options.default_base),
    ]
    if options.print_force_file:
        arguments.append("--print-force-file")
    if options.print_oxview:
        arguments.append("--print-oxview")
    return arguments


def build_vhelix_to_oxdna_arguments(options, inputs):
    arguments = [str(inputs["vhelix"]), "--box", str(options.box)]
    if options.seed is not None:
        arguments.extend(["--seed", str(options.seed)])
    return arguments


def build_rpoly_to_oxdna_arguments(options, inputs):
    arguments = [str(inputs["rpoly"])]
    if options.seed is not None:
        arguments.extend(["--seed", str(options.seed)])
    if options.print_oxview:
        arguments.append("-o")
    return arguments


def build_scadnano_to_oxdna_arguments(_options, inputs):
    return [str(inputs["design"])]


def _appended_outputs(inputs, role, suffixes):
    source = inputs[role]
    return [Path(str(source) + suffix) for suffix in suffixes]


def _basename_outputs(inputs, role, suffixes):
    source = inputs[role]
    return [source.parent / (source.name + suffix) for suffix in suffixes]


def _pdb_preview_structure(paths):
    parser = PDBParser(PERMISSIVE=False, QUIET=True)
    structures = []
    for path in paths:
        structure = parser.get_structure("oxdna_to_pdb_preview", str(path))
        if not any(structure.get_atoms()):
            raise ValueError(f"{path.name} contains no atoms")
        structures.append(structure)

    if len(structures) == 1:
        return structures[0]

    preview = Structure("oxdna_to_pdb_preview")
    model = Model(0)
    preview.add(model)
    chain_identifiers = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    chain_number = 0
    for structure in structures:
        for chain in structure[0]:
            copied_chain = deepcopy(chain)
            copied_chain.id = (
                chain_identifiers[chain_number]
                if chain_number < len(chain_identifiers)
                else f"chain_{chain_number + 1}"
            )
            model.add(copied_chain)
            chain_number += 1
    return preview


async def _save_pdb_preview(paths, node_runner):
    structure = _pdb_preview_structure(paths)
    node_runner.structure = await save_structure(context.db, structure)


@node
async def xyz_to_oxdna(options: XYZToOxdnaInput, **kwargs) -> TacoConversionResult:
    """Generate an oxDNA topology and configuration from a centerline."""
    return await run_conversion(
        converter="XYZ to oxDNA",
        script_name="XYZ_oxDNA.py",
        file_inputs={
            "centerline": (options.centerline, "centerline.dat"),
            "sequence": (options.sequence if options.use_sequence else None, "sequence.dat"),
        },
        build_arguments=lambda paths: build_xyz_arguments(options, paths),
        required_outputs=lambda paths, _work: _appended_outputs(paths, "centerline", (".top", ".oxdna")),
        node_runner=kwargs["node_runner"],
    )


@node
async def oxdna_to_lammps(options: OxdnaToLammpsInput, **kwargs) -> TacoConversionResult:
    """Convert oxDNA topology/configuration files to a LAMMPS data file."""
    return await run_conversion(
        converter="oxDNA to LAMMPS",
        script_name="oxDNA_LAMMPS.py",
        file_inputs={
            "topology": (options.topology, "input.top"),
            "configuration": (options.configuration, "input.oxdna"),
        },
        build_arguments=lambda paths: build_oxdna_to_lammps_arguments(options, paths),
        required_outputs=lambda paths, _work: [Path(str(paths["configuration"]) + ".lammps")],
        node_runner=kwargs["node_runner"],
    )


@node
async def lammps_to_oxdna(options: LammpsToOxdnaInput, **kwargs) -> TacoConversionResult:
    """Convert a LAMMPS data file and optional trajectory to oxDNA files."""
    return await run_conversion(
        converter="LAMMPS to oxDNA",
        script_name="LAMMPS_oxDNA.py",
        file_inputs={
            "data_file": (options.data_file, "data.lammps"),
            "trajectory": (options.trajectory if options.use_trajectory else None, "trajectory.dump"),
        },
        build_arguments=lambda paths: build_lammps_to_oxdna_arguments(options, paths),
        required_outputs=lambda paths, work: [
            work / f"{paths['data_file'].name}.top",
            work / f"{paths['data_file'].name}.oxdna",
        ],
        node_runner=kwargs["node_runner"],
    )


@node
async def oxdna_to_pdb(options: OxdnaToPdbInput, **kwargs) -> SimstackResult:
    """Convert oxDNA topology/configuration files to an all-atom PDB.

    SimstackResult:
        result (TacoConversionResult): Converter result and downloadable files.
        structure (StructureRecord): Generated structure for the biomolecule viewer, when available.
        files (List[FileStack]): Downloadable generated PDB file(s).
    """
    return await run_conversion(
        converter="oxDNA to PDB",
        script_name="oxDNA_PDB.py",
        file_inputs={
            "topology": (options.topology, "input.top"),
            "configuration": (options.configuration, "input.oxdna"),
            "rmsf_file": (options.rmsf_file if options.use_rmsf_file else None, "rmsf.txt"),
        },
        build_arguments=lambda paths: build_oxdna_to_pdb_arguments(options, paths),
        required_outputs=lambda paths, _work: (
            [] if options.one_file_per_strand else [Path(str(paths["configuration"]) + ".pdb")]
        ),
        output_globs=lambda paths, _work: (
            [f"{paths['configuration'].name}_*.pdb"] if options.one_file_per_strand else []
        ),
        required_globs=lambda paths, _work: (
            [f"{paths['configuration'].name}_*.pdb"] if options.one_file_per_strand else []
        ),
        process_outputs=lambda paths: _save_pdb_preview(paths, kwargs["node_runner"]),
        return_node_runner=True,
        node_runner=kwargs["node_runner"],
    )


@node
async def pdb_to_oxdna(options: PdbToOxdnaInput, **kwargs) -> TacoConversionResult:
    """Convert a PDB file to oxDNA topology and configuration files."""
    return await run_conversion(
        converter="PDB to oxDNA",
        script_name="PDB_oxDNA.py",
        file_inputs={"pdb": (options.pdb, "input.pdb")},
        build_arguments=lambda paths: build_pdb_to_oxdna_arguments(options, paths),
        required_outputs=lambda paths, work: _basename_outputs(paths, "pdb", (".top", ".oxdna")),
        node_runner=kwargs["node_runner"],
    )


@node
async def cadnano_to_oxdna(options: CadnanoToOxdnaInput, **kwargs) -> TacoConversionResult:
    """Convert a cadnano design to oxDNA files and optional design artifacts."""
    return await run_conversion(
        converter="cadnano to oxDNA",
        script_name="cadnano_oxDNA.py",
        file_inputs={
            "design": (options.design, "design.json"),
            "sequence": (options.sequence if options.use_sequence else None, "sequence.dat"),
        },
        build_arguments=lambda paths: build_cadnano_to_oxdna_arguments(options, paths),
        required_outputs=lambda paths, work: [
            *_basename_outputs(paths, "design", (".top", ".oxdna")),
            *([work / "virt2nuc"] if options.print_virt2nuc else []),
            *([work / f"{paths['design'].name}.oxview"] if options.print_oxview else []),
        ],
        node_runner=kwargs["node_runner"],
    )


@node
async def cando_to_oxdna(options: CandoToOxdnaInput, **kwargs) -> TacoConversionResult:
    """Convert a CanDo design to oxDNA files and an optional force file."""
    return await run_conversion(
        converter="CanDo to oxDNA",
        script_name="CanDo_oxDNA.py",
        file_inputs={"cando": (options.cando, "design.cando")},
        build_arguments=lambda paths: build_cando_to_oxdna_arguments(options, paths),
        required_outputs=lambda paths, _work: [
            *_appended_outputs(paths, "cando", (".top", ".oxdna")),
            *(_appended_outputs(paths, "cando", (".forces.txt",)) if options.print_force_file else []),
        ],
        node_runner=kwargs["node_runner"],
    )


@node
async def tiamat_to_oxdna(options: TiamatToOxdnaInput, **kwargs) -> TacoConversionResult:
    """Convert a Tiamat design to oxDNA files and optional extra artifacts."""
    return await run_conversion(
        converter="Tiamat to oxDNA",
        script_name="Tiamat_oxDNA.py",
        file_inputs={"tiamat": (options.tiamat, "design.json")},
        build_arguments=lambda paths: build_tiamat_to_oxdna_arguments(options, paths),
        required_outputs=lambda paths, _work: [
            *_appended_outputs(paths, "tiamat", (".top", ".oxdna")),
            *(_appended_outputs(paths, "tiamat", (".forces.txt",)) if options.print_force_file else []),
            *(_appended_outputs(paths, "tiamat", (".oxview",)) if options.print_oxview else []),
        ],
        node_runner=kwargs["node_runner"],
    )


@node
async def vhelix_to_oxdna(options: VhelixToOxdnaInput, **kwargs) -> TacoConversionResult:
    """Convert a Maya vHelix file to oxDNA topology and configuration."""
    return await run_conversion(
        converter="vHelix to oxDNA",
        script_name="vHelix_oxDNA.py",
        file_inputs={"vhelix": (options.vhelix, "design.ma")},
        build_arguments=lambda paths: build_vhelix_to_oxdna_arguments(options, paths),
        required_outputs=lambda paths, work: [
            work / f"{paths['vhelix'].name}.top",
            work / f"{paths['vhelix'].name}.oxdna",
        ],
        node_runner=kwargs["node_runner"],
    )


@node
async def rpoly_to_oxdna(options: RpolyToOxdnaInput, **kwargs) -> TacoConversionResult:
    """Convert an rpoly wireframe design to oxDNA and optional oxView."""
    return await run_conversion(
        converter="rpoly to oxDNA",
        script_name="rpoly_oxDNA.py",
        file_inputs={"rpoly": (options.rpoly, "design.rpoly")},
        build_arguments=lambda paths: build_rpoly_to_oxdna_arguments(options, paths),
        required_outputs=lambda paths, work: [
            work / f"{paths['rpoly'].name}.top",
            work / f"{paths['rpoly'].name}.oxdna",
            *([work / f"{paths['rpoly'].name}.oxview"] if options.print_oxview else []),
        ],
        node_runner=kwargs["node_runner"],
    )


@node
async def scadnano_to_oxdna(options: ScadnanoToOxdnaInput, **kwargs) -> TacoConversionResult:
    """Convert a scadnano design to oxDNA topology and configuration files."""
    return await run_conversion(
        converter="scadnano to oxDNA",
        script_name="scadnano_oxDNA.py",
        file_inputs={"design": (options.design, "design.sc")},
        build_arguments=lambda paths: build_scadnano_to_oxdna_arguments(options, paths),
        required_outputs=lambda paths, work: _basename_outputs(paths, "design", (".top", ".oxdna")),
        node_runner=kwargs["node_runner"],
    )


__all__ = [
    "xyz_to_oxdna",
    "oxdna_to_lammps",
    "lammps_to_oxdna",
    "oxdna_to_pdb",
    "pdb_to_oxdna",
    "cadnano_to_oxdna",
    "cando_to_oxdna",
    "tiamat_to_oxdna",
    "vhelix_to_oxdna",
    "rpoly_to_oxdna",
    "scadnano_to_oxdna",
]