"""Shared pieces for the tests. They need no dataset, no GPU and no internet:
everything runs on the small bundle in demo/."""

import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from webapp import inference, server, telemetry  # noqa: E402

DEMO_RUN = os.path.join(ROOT, "demo", "run")
DEMO_SAMPLES = os.path.join(ROOT, "demo", "samples")
TEST_PATCH = "group2/patch_40098.npz"  # from the held-out fold


@pytest.fixture(scope="session")
def bundle():
    torch.manual_seed(0)
    return inference.load_bundle(DEMO_RUN, fold=1, device="cpu")


@pytest.fixture
def client(bundle, monkeypatch):
    """The real web app with the demo model in it, and fresh counters."""
    from fastapi.testclient import TestClient

    monkeypatch.setitem(server.STATE, "bundle", bundle)
    monkeypatch.setitem(server.STATE, "samples_dir", DEMO_SAMPLES)
    monkeypatch.setattr(server, "TELEMETRY", telemetry.Telemetry())
    return TestClient(server.app, raise_server_exceptions=False)
