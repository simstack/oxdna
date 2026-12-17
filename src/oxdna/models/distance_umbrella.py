from odmantic import Field, Model, Reference
from simstack.models import FileStack, simstack_model

from .fusion_score import OxdnaFusionScoreResult


@simstack_model
class OxdnaFusionUmbrellaSettings(Model):
    field_name: str = "OxdnaFusionUmbrellaSettings"
    windows: int = Field(ge=2)
    max_separation: float = Field(gt=0)
    spring_stiffness: float = Field(gt=0)
    steps: int = Field(gt=0)
    equilibration_steps: int = Field(ge=0)
    print_conf_interval: int = Field(gt=0)
    discard_fraction: float = Field(ge=0, lt=1)
    seed: int
    histogram_bins: int = Field(default=100, ge=2)


@simstack_model
class OxdnaFusionUmbrellaResult(Model):
    field_name: str = "OxdnaFusionUmbrellaResult"
    system_name: str
    fusion_score: OxdnaFusionScoreResult = Reference()
    folder: FileStack = Reference()
    windows: int
    frame_count: int
    sampled_frame_count: int
    temperature_C: float
    salt_M: float