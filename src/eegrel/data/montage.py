"""Map the channels of one EDF file onto the modelling montage.

Two cases exist in CHB-MIT:

* **bipolar files** (almost all): the pair, e.g. ``FP1-F7``, is stored
  directly. If a label is duplicated (``T8-P8``) the FIRST occurrence is used,
  which is the one sitting in its natural place in the double-banana chain.
* **referential files** (chb12_27/28/29): each electrode is stored against a
  common reference (``F7-CS2`` or just ``F7``). A bipolar pair is derived as

      FP1-F7 = (FP1 - REF) - (F7 - REF)

  — the common reference cancels out ("re-referencing").
"""

from __future__ import annotations

from dataclasses import dataclass

from .channels import normalize_label


@dataclass(frozen=True)
class ChannelSource:
    pair: str                 # target pair, e.g. "FP1-F7"
    mode: str                 # "bipolar" | "derived"
    index_a: int              # header index of the pair (bipolar) or anode (derived)
    index_b: int | None       # header index of the cathode (derived only)


class MontageError(ValueError):
    """Raised when a file cannot provide every pair of the montage."""


def _electrode_map(labels: list[str], aliases: dict[str, str], ref_suffixes: list[str]) -> dict[str, int]:
    """Electrode name -> header index, for referential labels like 'F7-CS2' or 'F7'."""
    out: dict[str, int] = {}
    suffixes = [s.upper() for s in ref_suffixes]
    for i, lab in enumerate(labels):
        n = normalize_label(lab)
        for s in suffixes:
            if n.endswith(s):
                n = n[: -len(s)]
                break
        else:
            if "-" in n:            # a genuine bipolar pair, not an electrode
                continue
        n = aliases.get(n, n)
        if n and n not in out:      # first occurrence wins
            out[n] = i
    return out


def resolve_montage(labels: list[str], pairs: list[str], aliases: dict[str, str] | None = None,
                    ref_suffixes: list[str] | None = None) -> list[ChannelSource]:
    aliases = {k.upper(): v.upper() for k, v in (aliases or {}).items()}
    norm = [normalize_label(x) for x in labels]
    electrodes = _electrode_map(labels, aliases, ref_suffixes or [])

    sources, missing = [], []
    for pair in pairs:
        p = normalize_label(pair)
        if p in norm:
            sources.append(ChannelSource(pair, "bipolar", norm.index(p), None))
            continue
        anode, cathode = p.split("-")
        if anode in electrodes and cathode in electrodes:
            sources.append(ChannelSource(pair, "derived", electrodes[anode], electrodes[cathode]))
        else:
            missing.append(pair)
    if missing:
        raise MontageError(f"cannot build {len(missing)} pair(s): {', '.join(missing)}")
    return sources
