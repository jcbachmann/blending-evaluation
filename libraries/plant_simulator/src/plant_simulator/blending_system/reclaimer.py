from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .stockpile import Stockpile


class Reclaimer:
    def __init__(self, max_speed: float):
        self.stockpile: Stockpile | None = None
        self.max_speed = max_speed

    def reclaim(self):
        if self.reclaiming_finished():
            return 0, 0
        assert self.stockpile is not None
        return self.stockpile.reclaim(self.max_speed)

    def reclaiming_finished(self):
        return self.stockpile is None or self.stockpile.reclaiming_finished()
