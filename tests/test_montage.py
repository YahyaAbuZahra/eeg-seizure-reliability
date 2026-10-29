"""Montage resolution, using the exact header labels found on the server."""

import pytest

from eegrel.config import load_config
from eegrel.data.montage import MontageError, resolve_montage

CFG = load_config()["montage"]
PAIRS, ALIASES, REFS = CFG["pairs"], CFG["electrode_aliases"], CFG["reference_suffixes"]

# chb12_27.edf — referential to CS2
CHB12_27 = ['F7-CS2', 'T7-CS2', 'P7-CS2', '-', 'FP1-CS2', 'F3-CS2', 'C3-CS2', 'P3-CS2', 'O1-CS2', '-',
            'FZ-CS2', 'CZ-CS2', 'PZ-CS2', '-', 'FP2-CS2', 'F4-CS2', 'C4-CS2', 'P4-CS2', 'O2-CS2', '-',
            'F8-CS2', 'T8-CS2', 'P8-CS2', '-', 'C2-CS2', 'C6-CS2', 'CP2-CS2', 'CP4-CS2', 'CP6-CS2']
# chb12_28.edf — single-electrode labels, with O1 written as "01"
CHB12_28 = ['F7', 'T7', 'P7', '-', 'FP1', 'F3', 'C3', 'P3', '01', '-', 'FZ', 'CZ', 'PZ', '-', 'FP2', 'F4',
            'C4', 'P4', 'O2', '-', 'F8', 'T8', 'P8', 'EKG1-CHIN', 'C2', 'C6', 'CP2', 'CP4', 'CP6']
# standard 23-channel bipolar file (T8-P8 twice)
STANDARD = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4',
            'C4-P4', 'P4-O2', 'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2', 'FZ-CZ', 'CZ-PZ', 'P7-T7', 'T7-FT9',
            'FT9-FT10', 'FT10-T8', 'T8-P8']


def test_standard_file_is_pure_bipolar_and_uses_first_t8p8():
    src = resolve_montage(STANDARD, PAIRS, ALIASES, REFS)
    assert len(src) == 18 and all(s.mode == "bipolar" for s in src)
    t8p8 = next(s for s in src if s.pair == "T8-P8")
    assert t8p8.index_a == 14            # first occurrence, not index 22


def test_cs2_referential_file_is_derived():
    src = resolve_montage(CHB12_27, PAIRS, ALIASES, REFS)
    s = next(s for s in src if s.pair == "FP1-F7")
    assert s.mode == "derived" and CHB12_27[s.index_a] == "FP1-CS2" and CHB12_27[s.index_b] == "F7-CS2"


def test_zero_instead_of_O_is_repaired():
    src = resolve_montage(CHB12_28, PAIRS, ALIASES, REFS)
    s = next(s for s in src if s.pair == "P7-O1")
    assert CHB12_28[s.index_b] == "01"


def test_without_alias_the_file_is_rejected():
    with pytest.raises(MontageError, match="P7-O1"):
        resolve_montage(CHB12_28, PAIRS, {}, REFS)


def test_eighteen_channel_file_without_transverse_chain_is_fine():
    resolve_montage(STANDARD[:18], PAIRS, ALIASES, REFS)
