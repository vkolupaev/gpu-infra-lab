"""Offline tests of scripts/llmd_probe.py (no network, no GPU)."""

import llmd_probe


def test_first_divergence():
    assert llmd_probe.first_divergence("abc", "abc") is None
    assert llmd_probe.first_divergence("abc", "abd") == 2
    assert llmd_probe.first_divergence("abc", "abcd") == 3
    assert llmd_probe.first_divergence("", "x") == 0


def test_unknown_mode_is_an_error():
    assert llmd_probe.main([]) == 2
    assert llmd_probe.main(["nope"]) == 2
