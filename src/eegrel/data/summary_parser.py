"""Parser for CHB-MIT ``chbXX-summary.txt`` files.

Why a dedicated, tested parser?
  The summary files are hand-written and inconsistent. Known quirks:
    * "Seizure 1 Start Time" vs "Seizure Start Time" (no index)
    * typos in the index (chb09_08 lists "Seizure 1 End Time" for seizure 2)
    * irregular spacing ("End Time:  3114 seconds")
    * "Channels changed:" blocks that change the montage mid-case
    * clock times past midnight written as 25:00:13, 27:09:34 ...
  We therefore pair start/end times BY ORDER (never by the printed index)
  and cross-check against the declared "Number of Seizures in File".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_FILE_RE = re.compile(r"^File Name:\s*(\S+)", re.M)
_NSZ_RE = re.compile(r"Number of Seizures in File:\s*(\d+)")
_START_RE = re.compile(r"Seizure\s*\d*\s*Start Time:\s*(\d+(?:\.\d+)?)\s*seconds", re.I)
_END_RE = re.compile(r"Seizure\s*\d*\s*End Time:\s*(\d+(?:\.\d+)?)\s*seconds", re.I)
_FSTART_RE = re.compile(r"File Start Time:\s*([\d:]+)")
_FEND_RE = re.compile(r"File End Time:\s*([\d:]+)")
_CHAN_RE = re.compile(r"^Channel\s+\d+:\s*(.*?)\s*$", re.M)
_SFREQ_RE = re.compile(r"Data Sampling Rate:\s*(\d+)\s*Hz")


@dataclass
class SummaryRecord:
    file_name: str
    file_start: str | None
    file_end: str | None
    n_seizures_declared: int
    seizures: list[tuple[float, float]] = field(default_factory=list)
    summary_channels: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


def _channel_blocks(text: str) -> list[tuple[int, list[str]]]:
    """Return (position, channel list) for every channel listing in the text."""
    blocks = []
    for m in re.finditer(r"(Channels in EDF Files:|Channels changed:)", text):
        # the block ends at the next blank line followed by non-"Channel" text
        tail = text[m.end():]
        stop = re.search(r"\n\s*\n(?!\s*Channel\s+\d+)", tail)
        body = tail[: stop.start()] if stop else tail
        chans = _CHAN_RE.findall(body)
        if chans:
            blocks.append((m.start(), chans))
    return blocks


def parse_summary_text(text: str) -> tuple[list[SummaryRecord], int | None]:
    """Parse the full text of one summary file.

    Returns the list of per-file records and the declared sampling rate.
    """
    text = text.replace("\r\n", "\n")
    sfreq_m = _SFREQ_RE.search(text)
    sfreq = int(sfreq_m.group(1)) if sfreq_m else None
    chan_blocks = _channel_blocks(text)

    starts = [m.start() for m in _FILE_RE.finditer(text)] + [len(text)]
    records: list[SummaryRecord] = []
    for i in range(len(starts) - 1):
        block = text[starts[i]: starts[i + 1]]
        # cut the block at the next channel listing (it belongs to later files)
        cut = re.search(r"Channels (in EDF Files|changed):", block)
        if cut:
            block = block[: cut.start()]

        name = _FILE_RE.search(block).group(1)
        nsz_m = _NSZ_RE.search(block)
        declared = int(nsz_m.group(1)) if nsz_m else 0
        st = [float(x) for x in _START_RE.findall(block)]
        en = [float(x) for x in _END_RE.findall(block)]

        fs, fe = _FSTART_RE.search(block), _FEND_RE.search(block)
        rec = SummaryRecord(
            file_name=name,
            file_start=fs.group(1) if fs else None,
            file_end=fe.group(1) if fe else None,
            n_seizures_declared=declared,
        )
        if not nsz_m:
            rec.issues.append("missing 'Number of Seizures' line")
        if len(st) != len(en):
            rec.issues.append(f"{len(st)} start times vs {len(en)} end times")
        for s, e in zip(st, en, strict=False):  # mismatch already flagged above
            if e <= s:
                rec.issues.append(f"seizure end {e} <= start {s}")
            rec.seizures.append((s, e))
        if len(rec.seizures) != declared:
            rec.issues.append(f"declared {declared} seizures, parsed {len(rec.seizures)}")

        # montage in force = last channel listing that appears before this file
        active = [c for pos, c in chan_blocks if pos < starts[i]]
        rec.summary_channels = active[-1] if active else []
        records.append(rec)
    return records, sfreq


def parse_summary_file(path: str | Path) -> tuple[list[SummaryRecord], int | None]:
    return parse_summary_text(Path(path).read_text(encoding="latin-1"))


def parse_subject_info(path: str | Path) -> dict[str, dict]:
    """Parse PhysioNet SUBJECT-INFO (case -> sex, age)."""
    out = {}
    for line in Path(path).read_text(encoding="latin-1").splitlines():
        m = re.match(r"^\s*(chb\d+)\s+([MF])\s+([\d.]+)", line)
        if m:
            out[m.group(1)] = {"sex": m.group(2), "age": float(m.group(3))}
    return out
