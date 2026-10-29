"""Tests for the CHB-MIT summary parser, using real excerpts from PhysioNet."""

from pathlib import Path

from eegrel.data.summary_parser import parse_summary_file, parse_summary_text

FIX = Path(__file__).parent / "fixtures"


def _by_name(records):
    return {r.file_name: r for r in records}


def test_sampling_rate_and_file_count():
    recs, sfreq = parse_summary_file(FIX / "chb09-summary.txt")
    assert sfreq == 256
    assert len(recs) == 19


def test_typo_in_seizure_index_is_handled_by_order():
    # chb09_08 prints "Seizure 1 End Time" for the SECOND seizure.
    recs = _by_name(parse_summary_file(FIX / "chb09-summary.txt")[0])
    r = recs["chb09_08.edf"]
    assert r.seizures == [(2951, 3030), (9196, 9267)]
    assert r.issues == []


def test_channel_change_applies_to_following_files_only():
    recs = _by_name(parse_summary_file(FIX / "chb09-summary.txt")[0])
    assert "VNS" not in recs["chb09_01.edf"].summary_channels
    assert "VNS" in recs["chb09_02.edf"].summary_channels
    assert "VNS" in recs["chb09_19.edf"].summary_channels


def test_multiple_montage_changes_and_monopolar_block():
    recs = _by_name(parse_summary_file(FIX / "chb12-summary.txt")[0])
    assert "FP1-F7" in recs["chb12_06.edf"].summary_channels
    assert "F7-CS2" in recs["chb12_27.edf"].summary_channels      # referential montage
    assert "F7" in recs["chb12_28.edf"].summary_channels          # single-electrode labels
    assert "LOC-ROC" in recs["chb12_32.edf"].summary_channels     # back to bipolar + EOG
    assert len(recs["chb12_27.edf"].seizures) == 6
    assert recs["chb12_09.edf"].seizures == [(3082, 3114), (3503, 3535)]  # double spaces


def test_unindexed_seizure_lines_and_count_mismatch():
    text = (
        "Data Sampling Rate: 256 Hz\n\n"
        "File Name: chbXX_01.edf\nNumber of Seizures in File: 2\n"
        "Seizure Start Time: 10 seconds\nSeizure End Time: 20 seconds\n"
    )
    (r,), _ = parse_summary_text(text)
    assert r.seizures == [(10, 20)]
    assert any("declared 2" in i for i in r.issues)
