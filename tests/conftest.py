"""Shared test settings: the tiny test grids (2 points per wavelength) keep the FD reference at the GI grid refined
twice, instead of refining it up to MIN_FD_PPW points per wavelength (accuracy of the reference is not tested here)."""
import pytest


@pytest.fixture(autouse=True)
def _coarse_fd_reference(monkeypatch):
    import nap_wave.reference as reference
    monkeypatch.setattr(reference, "MIN_FD_PPW", 0)
