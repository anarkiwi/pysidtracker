"""PSID/RSID v5 SID panning: per-SID L/C/R positions from header flags bits 6-9."""

from enum import IntEnum

MAX_SIDS = 15


class PanLayout(IntEnum):
    """SID Panning Layout, flags bits 6-7."""

    STANDARD = 0
    LCR = 1
    CENTER_FIRST = 2
    FULLY_CENTERED = 3


class PanMode(IntEnum):
    """SID Panning Mode, flags bits 8-9."""

    DIRECT = 0
    REVERSE = 1
    GROUP = 2
    SPREAD = 3


def _cycle(pattern: str, count: int) -> str:
    return (pattern * count)[:count]


def _side_count(count: int) -> int:
    return count // 3


def _direct(count: int, layout: PanLayout) -> str:
    if layout == PanLayout.FULLY_CENTERED or count == 1:
        return "C" * count
    if layout == PanLayout.STANDARD:
        return _cycle("LR", count)
    if layout == PanLayout.LCR:
        return _cycle("LCR", count)
    centre = count - 2 * _side_count(count)
    return "C" * centre + _cycle("LR", count - centre)


def _reverse(count: int, layout: PanLayout) -> str:
    mirrored = _direct(count, layout).translate(str.maketrans("LR", "RL"))
    if layout == PanLayout.CENTER_FIRST:
        return mirrored.replace("C", "") + "C" * mirrored.count("C")
    return mirrored


def _lcr_block(count: int) -> str:
    side = (count + 1) // 3
    return "L" * side + "C" * (count - 2 * side) + "R" * side


def _group(count: int, layout: PanLayout) -> str:
    if layout == PanLayout.FULLY_CENTERED or count == 1:
        return "C" * count
    if layout == PanLayout.STANDARD:
        if count == 2:
            return "LR"
        return _cycle("LLRR", count)
    if layout == PanLayout.LCR:
        if count < 10:
            return _lcr_block(count)
        return _lcr_block(6) + _lcr_block(count - 6)
    side = _side_count(count)
    head = "C" * (count - 2 * side)
    if side == 1:
        return head + "LR"
    if side % 2:
        return head + "LLLRRR" + "LLRR" * ((side - 3) // 2)
    return head + "LLRR" * (side // 2)


def _spread(count: int, layout: PanLayout) -> str:
    if layout == PanLayout.FULLY_CENTERED or count == 1:
        return "C" * count
    if layout == PanLayout.STANDARD:
        right = count // 2
        return "L" * (count - right) + "R" * right
    side = _side_count(count)
    centre = "C" * (count - 2 * side)
    if layout == PanLayout.LCR:
        return "L" * side + centre + "R" * side
    return centre + "L" * side + "R" * side


_MODES = {
    PanMode.DIRECT: _direct,
    PanMode.REVERSE: _reverse,
    PanMode.GROUP: _group,
    PanMode.SPREAD: _spread,
}


def sid_panning(count: int, layout: int, mode: int) -> str:
    """Return one of "L", "C" or "R" per SID, SID #1 first."""
    if not 1 <= count <= MAX_SIDS:
        raise ValueError(f"SID count {count} outside 1..{MAX_SIDS}")
    return _MODES[PanMode(mode)](count, PanLayout(layout))


def panning_from_flags(flags: int, count: int) -> str:
    """sid_panning with layout from flags bits 6-7 and mode from bits 8-9."""
    return sid_panning(count, (flags >> 6) & 3, (flags >> 8) & 3)
