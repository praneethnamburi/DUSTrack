"""DLC 3.0.x (stable) compatibility regressions.

DLC 3.0.0+ validates ``pytorch_config.yaml`` with a strict pydantic
schema (``extra="forbid"``). DUSTrack used to write the TensorFlow-era
``multi_step`` key into it before every train, which <=3.0.0rc14
silently ignored and 3.0.0+ rejects ("multi_step: Extra inputs are not
permitted"). Reported by an external user on 2026-10-29.
"""
from unittest.mock import MagicMock

import pytest

from dustrack import dlcloader
from dustrack.dlcinterface import DLCProject


class _Stub(DLCProject):
    def __init__(self):  # no DLC / project on disk needed
        self.config_path = "config.yaml"
        self.edit_config = MagicMock(name="edit_config")
        self.get_pose_cfg_file = MagicMock(return_value="pose_cfg.yaml")


@pytest.fixture
def fake_dlc(monkeypatch):
    dlc = MagicMock(name="deeplabcut")
    monkeypatch.setattr(dlcloader, "deeplabcut", dlc, raising=False)
    return dlc


@pytest.mark.parametrize("is_dlc3", [True, False])
def test_multi_step_only_written_for_dlc2(monkeypatch, fake_dlc, is_dlc3):
    monkeypatch.setattr(dlcloader, "DLC3", is_dlc3, raising=False)
    p = _Stub()
    p.train(epochs=1)
    wrote_multi_step = any(
        "multi_step" in call.kwargs for call in p.edit_config.call_args_list
    )
    assert wrote_multi_step is (not is_dlc3)
    fake_dlc.train_network.assert_called_once()
