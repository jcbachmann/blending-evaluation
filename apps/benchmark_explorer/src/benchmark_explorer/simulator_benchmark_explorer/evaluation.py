from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bmh.benchmark.reference_meta import ReferenceMeta


class Evaluation:
    def __init__(self, identifier: str, path: str):
        self.identifier = identifier
        self.path = path
        self.references: dict[str, ReferenceMeta] | None = None

    def __str__(self):
        return self.identifier
