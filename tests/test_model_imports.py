from oxdna import models
from oxdna.models import (
    build_complex,
    biomolecular_sequences,
    biopython_records,
    dna_alignment,
    distance_umbrella,
    fusion_score,
    system,
)


def test_public_models_are_source_model_classes():
    public_models = {
        "AtomGroup": biopython_records,
        "AtomRecord": biopython_records,
        "ChainRecord": biopython_records,
        "ModelRecord": biopython_records,
        "ResidueRecord": biopython_records,
        "ResidueVariant": biopython_records,
        "StructureRecord": biopython_records,
        "DNAAlignmentResult": dna_alignment,
        "BuildComplexResult": build_complex,
        "BuildComplexSettings": build_complex,
        "OxdnaFusionUmbrellaResult": distance_umbrella,
        "OxdnaFusionUmbrellaSettings": distance_umbrella,
        "OxdnaFusionScoreResult": fusion_score,
        "OxdnaFusionScoreSettings": fusion_score,
        "OxdnaFusionScoreSystem": fusion_score,
        "OxdnaFusionScoreXInput": fusion_score,
        "BioMolecularSequenceSystem": biomolecular_sequences,
        "NucleicAcidStrand": biomolecular_sequences,
        "ProteinSequence": biomolecular_sequences,
        "OxdnaBackend": system,
        "OxdnaConfigurationResult": system,
        "OxdnaData": system,
        "OxdnaFolderResult": system,
        "OxdnaFragment": system,
        "OxdnaFusion": system,
        "OxdnaPairEnergies": system,
        "OxdnaPdbInput": system,
        "OxdnaPartner": system,
        "OxdnaProduction": system,
        "OxdnaUmbrellaAnalysis": system,
        "OxdnaUmbrellaProduction": system,
        "OxdnaUmbrellaRound": system,
        "OxdnaUmbrellaTune": system,
        "OxdnaUmbrellaWeights": system,
        "OxdnaWeightUpdate": system,
    }

    assert set(public_models) == set(models.__all__)
    for name, module in public_models.items():
        assert getattr(models, name) is getattr(module, name)


def test_dna_alignment_references_its_sibling_structure_record():
    assert dna_alignment.DNAAlignmentResult.model_fields["structure"].annotation is biopython_records.StructureRecord
