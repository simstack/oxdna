from pathlib import Path
from uuid import uuid4

import numpy as np

from simstack.core.context import context
from simstack.core.node import node
from simstack.models import FileStack
from simstack.models.charts_artifact import (
    AGChartAxisConfig,
    AGChartTitleConfig,
    AGLineSeriesConfig,
    ChartArtifactModel,
)

from oxdna.models.distance_umbrella import OxdnaFusionUmbrellaResult, OxdnaFusionUmbrellaSettings
from oxdna.models.biomolecular_sequences import BioMolecularSequenceSystem
from oxdna.models.fusion_score import OxdnaFusionScoreResult, OxdnaFusionScoreSettings
from oxdna.nodes._helpers import _as_stack
from oxdna.nodes.oxdna_fusion_score import _child_result, oxdna_fusion_score
from oxdna.part2_umbrella.distance_sampling import analyse_sampling, prepare_sampling
from oxdna.util.archive import pack_directory, unpack_directory
from oxdna.util.execution import run_oxdna_replicas
from oxdna.util.oxdna_io import write_json
from oxdna.util.sequence_parameters import OXDNA2_SEQUENCE_PARAMETERS


async def _save_fusion_umbrella_charts(node_runner, analysis, window_count):
    density_data = analysis["density"]
    density_series = []
    for window in range(1, window_count + 1):
        series_data = [
            {"distance": row["distance"], "density": row["density"]}
            for row in density_data
            if row["window"] == window
        ]
        density_series.append(AGLineSeriesConfig(
            xKey="distance",
            yKey="density",
            title=f"Window {window}",
            data=series_data,
        ))
    density_chart = ChartArtifactModel(
        parent_id=node_runner.task_id,
        title=AGChartTitleConfig(text="Observed COM-distance densities (all frames)"),
        data=density_data,
        series=density_series,
        axes=[
            AGChartAxisConfig(type="number", position="bottom", title="Partner COM distance (oxDNA units)"),
            AGChartAxisConfig(type="number", position="left", title="Probability density"),
        ],
    )
    await context.db.save(density_chart)

    pmf = analysis["pmf"]
    pmf_data = [
        {"distance": float(distance), "free_energy": float(value)}
        for distance, value in zip(pmf["centers"], pmf["free_energy"])
        if np.isfinite(value)
    ]
    pmf_chart = ChartArtifactModel(
        parent_id=node_runner.task_id,
        title=AGChartTitleConfig(text="COM-distance free-energy surface"),
        data=pmf_data,
        series=[AGLineSeriesConfig(
            xKey="distance",
            yKey="free_energy",
            title="WHAM PMF",
            data=pmf_data,
        )],
        axes=[
            AGChartAxisConfig(type="number", position="bottom", title="Partner COM distance (oxDNA units)"),
            AGChartAxisConfig(type="number", position="left", title="Free energy (kT)"),
        ],
    )
    await context.db.save(pmf_chart)


@node
async def fusion_umbrella(
    system_a: BioMolecularSequenceSystem,
    system_b: BioMolecularSequenceSystem,
    fusion_settings: OxdnaFusionScoreSettings,
    umbrella_settings: OxdnaFusionUmbrellaSettings,
    **kwargs,
) -> OxdnaFusionUmbrellaResult:
    """Run fusion scoring, then perpendicular COM-distance umbrella sampling and WHAM.

    SimstackResult:
        result (OxdnaFusionUmbrellaResult): Fusion score, window archive, and distance-analysis summary.
        files (List[FileStack]): Downloadable sampling archive and frame-distance/PMF CSV files.
    """
    node_runner = kwargs.get("node_runner")
    work = Path.cwd() / "fusion_umbrella" / uuid4().hex
    try:
        score_output = await oxdna_fusion_score(system_a, system_b, fusion_settings, **kwargs)
        score = _child_result(score_output, OxdnaFusionScoreResult, "oxdna_fusion_score")
        score_archive = await _as_stack(score.folder)
        fusion_folder = unpack_directory(score_archive, work / "fusion_unpacked")
        output = work / "sampling"
        sampling = prepare_sampling(
            fusion_folder,
            output,
            umbrella_settings,
            fusion_settings.salt_M,
            fusion_settings.temperature_C,
        )
        program = context.resource_config.get_program("fusion_umbrella")
        outcome = run_oxdna_replicas(
            output,
            OXDNA2_SEQUENCE_PARAMETERS,
            executable=program["run_command"],
        )
        if outcome["failures"]:
            details = "; ".join(
                f"{item['run']}: {item['detail']}" for item in outcome["failures"]
            )
            raise RuntimeError(f"distance umbrella windows failed: {details}")
        analysis = analyse_sampling(
            output,
            umbrella_settings,
            fusion_settings.temperature_C,
            fusion_folder,
        )
        write_json(output / "qc.json", {
            "step": "fusion_umbrella",
            "status": "ok",
            "problems": [],
            "warnings": [],
            "windows": len(sampling["targets"]),
            "frames": analysis["frame_count"],
            "sampled_frames": analysis["sampled_frame_count"],
        })
        archive = pack_directory(output)
        await context.db.save(archive)
        if node_runner is not None:
            await _save_fusion_umbrella_charts(node_runner, analysis, len(sampling["targets"]))
            node_runner.files.extend([
                archive,
                FileStack.from_local_file(analysis["distance_file"], in_memory=True),
                FileStack.from_local_file(analysis["density_file"], in_memory=True),
                FileStack.from_local_file(analysis["pmf_file"], in_memory=True),
            ])
        result = OxdnaFusionUmbrellaResult(
            system_name=fusion_settings.name,
            fusion_score=score,
            folder=archive,
            windows=len(sampling["targets"]),
            frame_count=analysis["frame_count"],
            sampled_frame_count=analysis["sampled_frame_count"],
            temperature_C=fusion_settings.temperature_C,
            salt_M=fusion_settings.salt_M,
        )
        if node_runner is not None:
            node_runner.result = result
            return node_runner.succeed()
        return result
    except Exception as exc:
        if node_runner is not None:
            node_runner.error(str(exc))
            return node_runner.fail(error_message=str(exc))
        raise