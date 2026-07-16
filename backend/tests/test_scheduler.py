"""Tests for the experimental label-split scheduler (no GPU required)."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.config import get_settings
from backend.services.scheduler import merge_segmentations, plan_submission, split_labels


def test_split_labels_round_robin():
    groups = split_labels([1, 2, 3, 4, 5], n=2)
    assert groups == [[1, 3, 5], [2, 4]]
    assert sum(len(g) for g in groups) == 5


def test_plan_single_when_disabled():
    settings = get_settings()
    settings.enable_label_split = False
    plan = plan_submission(settings, mode="automatic", label_prompt=list(range(1, 20)))
    assert plan.strategy == "single"


def test_plan_split_when_enabled(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "enable_label_split", True)
    monkeypatch.setattr(settings, "label_split_min_labels", 4)
    plan = plan_submission(settings, mode="automatic", label_prompt=[1, 2, 3, 4, 5, 6])
    assert plan.strategy == "split"
    assert len(plan.label_groups) == 2


def test_plan_never_splits_interactive(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "enable_label_split", True)
    plan = plan_submission(settings, mode="interactive", label_prompt=None)
    assert plan.strategy == "single"


def test_merge_segmentations(tmp_path):
    np = pytest.importorskip("numpy")
    nib = pytest.importorskip("nibabel")

    affine = np.eye(4)
    a = np.zeros((8, 8, 8), dtype=np.float32)
    a[1:3, :, :] = 1  # label 1 region
    b = np.zeros((8, 8, 8), dtype=np.float32)
    b[5:7, :, :] = 3  # label 3 region (disjoint from a, leaves background)
    pa = tmp_path / "a.nii.gz"
    pb = tmp_path / "b.nii.gz"
    nib.save(nib.Nifti1Image(a, affine), str(pa))
    nib.save(nib.Nifti1Image(b, affine), str(pb))

    out = tmp_path / "merged.nii.gz"
    merge_segmentations([pa, pb], out)
    merged = np.asarray(nib.load(str(out)).dataobj)
    assert set(np.unique(merged).tolist()) == {0.0, 1.0, 3.0}
    assert (merged[1:3] == 1).all()
    assert (merged[5:7] == 3).all()
    assert (merged[0] == 0).all()
