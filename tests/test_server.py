"""The web server: normal use, bad input, many users at once, telemetry."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from tests.conftest import TEST_PATCH
from webapp import inference, server


def ask(client, sample=TEST_PATCH):
    return client.post("/api/predict", data={"sample": sample})


def test_status_and_samples(client):
    status = client.get("/api/status").json()
    assert status["model_loaded"] and len(status["classes"]) == 20
    assert len(client.get("/api/samples").json()["samples"]) == 2


def test_predict_then_fetch_the_map_and_exports(client):
    res = ask(client)
    assert res.status_code == 200
    token = res.json()["token"]
    png = client.get("/api/map/{}/pred.png".format(token))
    assert png.status_code == 200 and png.content[:4] == b"\x89PNG"
    csv = client.get("/api/export/{}/fields.csv".format(token))
    assert csv.text.startswith("field_id,")


def test_bad_requests_get_a_clear_answer(client):
    assert ask(client, "").status_code == 400
    assert ask(client, "no_such_patch.npz").status_code == 404
    assert ask(client, "../../pyproject.toml").status_code == 400
    assert client.get("/api/map/unknown/pred.png").status_code == 404


def test_a_broken_file_does_not_kill_the_server(client, monkeypatch, tmp_path):
    (tmp_path / "broken.npz").write_bytes(b"this is not a patch")
    np.savez(tmp_path / "photo.npz", data=np.zeros((3, 128, 128)))  # one photo, not a year
    folder = server.STATE["samples_dir"]
    monkeypatch.setitem(server.STATE, "samples_dir", str(tmp_path))
    assert ask(client, "broken.npz").status_code == 400
    assert ask(client, "photo.npz").status_code == 400
    monkeypatch.setitem(server.STATE, "samples_dir", folder)
    assert ask(client).status_code == 200


def test_no_model_is_explained(client, monkeypatch):
    monkeypatch.setitem(server.STATE, "bundle", None)
    assert ask(client).status_code == 503


def test_out_of_memory_is_explained_and_the_next_request_works(client, monkeypatch):
    real = inference.predict

    def full_card(*args):
        raise torch.cuda.OutOfMemoryError("pretend the card is full")

    monkeypatch.setattr(inference, "predict", full_card)
    res = ask(client)
    assert res.status_code == 503 and "out of memory" in res.json()["detail"]
    monkeypatch.setattr(inference, "predict", real)
    assert ask(client).status_code == 200


def test_an_unknown_error_is_caught(client, monkeypatch):
    monkeypatch.setattr(inference, "predict", lambda *a: 1 / 0)
    res = ask(client)
    assert res.status_code == 500 and "detail" in res.json()


def test_many_users_wait_in_line_and_all_get_an_answer(client):
    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda _: ask(client).status_code, range(8)))
    assert codes == [200] * 8
    t = client.get("/api/telemetry").json()
    assert t["requests"] == 8 and t["errors"] == 0
    assert t["waiting_now"] == 0 and t["waiting_most"] >= 2


def test_a_full_line_says_busy(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_WAITING", 0)
    assert ask(client).status_code == 503


def test_telemetry_records_time_and_errors(client):
    ask(client)
    ask(client, "no_such_patch.npz")  # refused before the line, so not counted
    t = client.get("/api/telemetry").json()
    assert t["requests"] == 1 and t["run_ms"]["median"] > 0
    assert client.get("/telemetry").status_code == 200
