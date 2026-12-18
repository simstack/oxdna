# oxDNA sticky-end thermodynamics

SimStack nodes for one pair of complementary sticky ends. Part I (MD) reports the binding energy split into the oxDNA2 terms and by location. Part II (umbrella-sampled VMMC) reports the free-energy profile, bound fractions against temperature, and melting temperatures corrected for box volume and concentration.

The Python package lives under `src/oxdna`. `pyproject.toml` installs it for local tests, and the image copies the same source tree after using `pyproject.docker` as its install manifest. `vendor/` is a local oxDNA tarball and is not part of the repository.

## Nodes

| node | step |
|---|---|
| `oxdna_pdb_to_oxdna` | Convert an atomistic DNA PDB to topology and configuration |
| `dna_alignment` | Align DNA strands, return base-pair columns, and build idealized all-atom helices |
| `build_complex` | Align a DNA sequence system, add base-pair restraints, and relax it by staged-temperature MD |
| `fuse` | I.2 mutual-trap MD |
| `production_md` | I.3 production MD and checks |
| `pair_energies` | I.4 DNAnalysis and the energy decomposition |
| `fusion_umbrella` | Fuse two DNA systems, sample perpendicular partner COM distances, and report a WHAM free-energy surface |
| `fragment` | II.1 fragment, unbound start, initial weights |
| `umbrella_round` | II.2 one VMMC round |
| `update_weights` | II.2 weight update |
| `umbrella_tune` | II.2 repeat round + update until convergence or `max_rounds` |
| `umbrella_production` | II.3 production replicas and checks |
| `umbrella_analysis` | II.4 fractions, melting temperatures, F(n) |
| `oxdna_fusion_score_x` | Score uploaded oxDNA topology/configuration files and attach an all-atom PDB |

Each node takes inputs in dedicated models. `build_complex` takes both the sequence system and its annealing settings; fusion does not ask for umbrella lengths, and the umbrella round does not ask for the MD traps. `md_backend` is `CPU` or `CUDA` on the MD steps. `stop_on_qc_fail` decides whether a failed `qc.json` stops the node. oxDNA and DNAnalysis are taken from `PATH`. oxDNA 3.6.0 is refused for VMMC.

`oxdna_pdb_to_oxdna` takes an `OxdnaPdbInput` model containing a PDB file, its residue order (`35` or `53`), and an optional `models_as_strands` flag. It uses tacoxDNA's PDB converter and returns `OxdnaData`. By default only the first PDB model is converted; alternate locations use tacoxDNA's PDB parsing rules. Outside the container, install tacoxDNA and set `TACOXDNA_PDB_CONVERTER` to the path of `src/PDB_oxDNA.py`. Converted structures may require relaxation before simulation.

`fusion_umbrella` first runs `oxdna_fusion_score`, then starts CPU MD windows using an oxDNA COM spring between the two partner groups. `OxdnaFusionUmbrellaSettings` controls the number of distance windows, maximum COM separation, spring stiffness, run/equilibration steps, output interval, discard fraction, seed, and histogram resolution. The fusion settings supply salt concentration and temperature. The result archive includes the per-window runs and CSV files for all-frame distances, observed densities, and the WHAM free-energy surface; two chart artifacts show the all-frame window densities and the reweighted PMF. WHAM fails with an actionable error if the sampled windows do not form a connected overlap network.

`oxdna_fusion_score_x` accepts uploaded `.top` and `.dat` files through `OxdnaFusionScoreXInput`. Its defaults match the bundled YLs6 files: partner A strands `[1, 2, 3]`, partner B strands `[4, 5]`, sticky strands `3` and `4`, and sticky sequences `CGATTGACTCTC` and `GAGAGT`. It validates the native topology/configuration and cubic box, preserves the native particle numbering for MD and DNAnalysis, generates an all-atom PDB with tacoxDNA, and returns that PDB alongside the normal score archive. Override the partner and sticky-strand fields for other systems.

For a local YLs6 run, create `OxdnaFusionScoreXInput` with `FileStack.from_local_file(example_dir() / "YLs6.top", in_memory=True)` and the corresponding `YLs6.dat`, then call `oxdna_fusion_score_x` with an `OxdnaFusionScoreSettings` model after `await context.initialize()`. `yls6_smoke_settings()` returns a nested settings dictionary, not this model: use its top-level `name`, `salt_M`, `temperature_C`, and `stop_on_qc_fail` plus `md.md_backend`, `md.fusion_steps`, `md.trap_stiffness`, `md.trap_r0`, `md.print_conf_interval`, and `md.discard_fraction` to construct it. The smoke values specify CPU, `2000` fusion steps, `0.2` trap stiffness, `1.2` trap distance, and `0.118 M` salt.

The YLs6 nanostar-linker files live in `src/oxdna/data/example_YLs6/`. `src/oxdna/testing/yls6.py` builds the production settings (CUDA, the original step counts) and a short CPU smoke run, then one input model per node.

## Image

```bash
docker build -t oxdna:latest .
```

The image compiles oxDNA v3.8.1 with CUDA off and installs the SimStack package from `ww/new-features`. `config.toml` points the local resource at `oxdna:latest`.

A gitignored `simstack.toml` is required before calling nodes (`await context.initialize()` with no arguments). Then:

```bash
uv run create_model_table --dir src/oxdna/models --drops src --ignore-entrypoints
uv run create_node_table --dir src/oxdna/nodes --drops src --ignore-entrypoints
uv run python -m oxdna.testing.yls6_smoke
```

Do not use oxDNA 3.6.0 for VMMC with DNA2.

## Biomolecular sequences

`NucleicAcidStrand`, `ProteinSequence`, and `BioMolecularSequenceSystem` are available from `oxdna`. Sequence IDs are string primary keys within their respective collections. Nucleic acid sequences are stored as supplied in 5′→3′ order; no alphabet validation is performed.

Both sequence models provide `to_seq()`, `to_seqrecord()`, and `from_seqrecord()`. Nucleic acid records require a `molecule_type` annotation of `DNA` or `RNA`; absent `topology` means linear. Protein records accept an absent or `protein` molecule type and reject topology. These reserved annotations are generated from model fields and cannot be supplied in the model's `annotations`. Other annotations must contain strict JSON values. Undefined sequences, features, per-letter annotations, and database cross-references are rejected.

Save sequences separately with an ODMantic engine. A system stores their IDs in `nucleic_acid_ids` and `protein_ids`, preserving order and duplicates. After saving or loading the system, call `resolve(engine)` for a `SyncEngine` or `await resolve_async(engine)` for an `AIOEngine`; each returns a pair of sequence lists and raises `LookupError` if an ID is missing. Saving a system does not save its sequences.

## Biomolecular structures

Use an ODMantic `AIOEngine` connected to MongoDB to persist a Biopython structure:

```python
from Bio.PDB import PDBParser
from odmantic import AIOEngine
from oxdna.util import load_structure, save_structure

async def round_trip():
    engine = AIOEngine(database="structures")
    structure = PDBParser(QUIET=True).get_structure("example", "example.pdb")
    record = await save_structure(engine, structure)
    restored = await load_structure(engine, record)
    return restored
```

The public record types are exported from `oxdna.models`. Models, chains, residues and atoms retain their order and identifiers; atom coordinates, serial numbers, element, occupancy, B-factor, alternate locations and optional anisotropic and sigma data are preserved. Disordered atom and residue alternatives and their selections are preserved. Loading validates child counts, ordering and identifiers; missing or inconsistent records raise errors. Records created before child counts were introduced require migration.

`dna_alignment` accepts a `BioMolecularSequenceSystem` containing at least two non-empty DNA strands and no protein references. It globally aligns every strand pair in antiparallel orientation and returns a `DNAAlignmentResult` containing a SimStack `SimpleTable` of all aligned columns (including mismatches and gaps) and the persisted `StructureRecord`. The PDB contains all atoms, including hydrogens, for unambiguous A/C/G/T residues, using the bundled tacoxDNA all-atom DNA template. Each chain remains a continuous ideal helix; gaps affect the shared register but are not modeled as loops, and mismatched bases are rotated around their glycosidic bonds to reduce steric overlap. Multiple pair alignments are spatially separated. This is an idealized starting model, not a force-field-minimized or experimentally validated structure; ambiguous IUPAC bases remain valid for alignment but are rejected for atomistic construction.

`build_complex` takes a `BioMolecularSequenceSystem` and `BuildComplexSettings`. It accepts at least two linear DNA strands with only A/C/G/T bases and rejects protein references. Each antiparallel strand-pair alignment is ranked by its longest contiguous complementary run, then by its total complementary contacts; a deterministic greedy selection prevents any strand or nucleotide from receiving competing restraints. Every input strand appears once in the oxDNA topology. Selected pairs are seeded in separate straight duplex registers and held by mutual harmonic traps while MD runs through constant-temperature stages from `start_temperature_C` to `end_temperature_C`, inclusive, using `steps_per_stage` at each temperature. Velocities are initialized in the first stage and retained from each `last_conf.dat` on subsequent stages. The result reports selected strand indices as zero-based positions in the input system and `realized_pair_count`, the number of selected alignment contacts reported as hydrogen bonds in the final MD step; `selected_pair_count` is the denominator. The output archive contains each stage's input/log/configuration, selected and rejected assignments, the final configuration, and `contact_report.json` listing realized and unrealized particle pairs. This deterministic pair-selection heuristic is not a full multi-strand secondary-structure prediction; ambiguous or competing structures require user review.

Saving writes multiple documents without a transaction, so failure can leave partial records; deletion does not cascade. Atoms are embedded in residue documents, which are subject to MongoDB's document-size limit. Arbitrary `xtra` data, source headers, bonds and byte-identical PDB/mmCIF output are not preserved. This API is separate from the existing `pdb_to_oxdna` file conversion node.

## tacoxDNA converter nodes

The upstream tacoxDNA converter suite is vendored at `src/taxcoxDNA/util/tacoxDNA` from commit `d1a7488ecf07478a86248c99db9906c5ddef4721`. It is included in built wheels and the container package. The `taxcoxDNA` SimStack module exposes these file-to-file nodes; they run the bundled scripts in isolated temporary directories and return a `TacoConversionResult` containing the generated files:

| node | conversion |
|---|---|
| `xyz_to_oxdna` | Centerline XYZ to oxDNA |
| `oxdna_to_lammps` | oxDNA to LAMMPS |
| `lammps_to_oxdna` | LAMMPS to oxDNA, optionally with a trajectory |
| `oxdna_to_pdb` | oxDNA to all-atom PDB, optionally split by strand |
| `pdb_to_oxdna` | PDB to oxDNA |
| `cadnano_to_oxdna` | cadnano JSON to oxDNA, with optional sequence, oxView and virtual-helix mapping outputs |
| `cando_to_oxdna` | CanDo to oxDNA, optionally including force data |
| `tiamat_to_oxdna` | Tiamat to oxDNA, with optional force and oxView outputs |
| `vhelix_to_oxdna` | Maya vHelix to oxDNA |
| `rpoly_to_oxdna` | rpoly wireframe to oxDNA, optionally including oxView |
| `scadnano_to_oxdna` | scadnano JSON to oxDNA |

Each node has a dedicated input model exported from `taxcoxDNA.models`; optional upload fields are controlled by explicit checkboxes. The local converter is named `oxdna_pdb_to_oxdna`, leaving `pdb_to_oxdna` for this package. Initialize SimStack with `await context.initialize()` and register tables with `uv run create_model_table` followed by `uv run create_node_table`; the installed module entry point discovers this package without source-directory aliases.
