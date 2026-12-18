from importlib import import_module

try:
    from ._version import __version__
except ImportError:
    __version__ = "0.0.0"

from oxdna.models.biomolecular_sequences import (
    BioMolecularSequenceSystem,
    NucleicAcidStrand,
    ProteinSequence,
)
from oxdna.models.dna_alignment import DNAAlignmentResult
from oxdna.models.build_complex import BuildComplexResult, BuildComplexSettings
from oxdna.models.distance_umbrella import OxdnaFusionUmbrellaResult, OxdnaFusionUmbrellaSettings
from oxdna.models.fusion_score import (
    OxdnaFusionScoreResult,
    OxdnaFusionScoreSettings,
    OxdnaFusionScoreSystem,
    OxdnaFusionScoreXInput,
)
from oxdna.models.system import (
    OxdnaConfigurationResult,
    OxdnaData,
    OxdnaFolderResult,
    OxdnaFragment,
    OxdnaFusion,
    OxdnaPairEnergies,
    OxdnaPdbInput,
    OxdnaPartner,
    OxdnaProduction,
    OxdnaUmbrellaAnalysis,
    OxdnaUmbrellaProduction,
    OxdnaUmbrellaRound,
    OxdnaUmbrellaTune,
    OxdnaUmbrellaWeights,
    OxdnaWeightUpdate,
)

_WORKFLOW_EXPORTS = {
    "dna_alignment",
    "build_complex",
    "fragment",
    "fuse",
    "fusion_umbrella",
    "prepare_fusion",
    "prepare_fusion_oxdna",
    "fusion_score_output",
    "oxdna_fusion_score",
    "oxdna_fusion_score_x",
    "pair_energies",
    "oxdna_pdb_to_oxdna",
    "production_md",
    "umbrella_analysis",
    "umbrella_production",
    "umbrella_round",
    "umbrella_tune",
    "update_weights",
}


def __getattr__(name):
    if name not in _WORKFLOW_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    workflow = import_module(".nodes.workflow", __name__)
    value = getattr(workflow, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))

__all__ = [
    "BioMolecularSequenceSystem",
    "NucleicAcidStrand",
    "ProteinSequence",
    "DNAAlignmentResult",
    "BuildComplexResult",
    "BuildComplexSettings",
    "OxdnaFusionUmbrellaResult",
    "OxdnaFusionUmbrellaSettings",
    "OxdnaFusionScoreResult",
    "OxdnaFusionScoreSettings",
    "OxdnaFusionScoreSystem",
    "OxdnaFusionScoreXInput",
    "OxdnaConfigurationResult",
    "OxdnaData",
    "OxdnaFolderResult",
    "OxdnaFragment",
    "OxdnaFusion",
    "OxdnaPairEnergies",
    "OxdnaPdbInput",
    "OxdnaPartner",
    "OxdnaProduction",
    "OxdnaUmbrellaAnalysis",
    "OxdnaUmbrellaProduction",
    "OxdnaUmbrellaRound",
    "OxdnaUmbrellaTune",
    "OxdnaUmbrellaWeights",
    "OxdnaWeightUpdate",
    "fragment",
    "dna_alignment",
    "build_complex",
    "prepare_fusion",
    "prepare_fusion_oxdna",
    "fusion_score_output",
    "oxdna_fusion_score",
    "oxdna_fusion_score_x",
    "fuse",
    "pair_energies",
    "oxdna_pdb_to_oxdna",
    "production_md",
    "fusion_umbrella",
    "umbrella_analysis",
    "umbrella_production",
    "umbrella_round",
    "umbrella_tune",
    "update_weights",
    "__version__",
]
