from odmantic import Field, Model, Reference
from simstack.models import simstack_model
from simstack.models.simple_table import SimpleTable

from .biopython_records import StructureRecord


@simstack_model
class DNAAlignmentResult(Model):
    field_name: str = "DNAAlignmentResult"
    pair_table: SimpleTable = Reference()
    structure: StructureRecord = Reference()
    partner_a_strands: list[int] = Field(default_factory=list)
    partner_b_strands: list[int] = Field(default_factory=list)