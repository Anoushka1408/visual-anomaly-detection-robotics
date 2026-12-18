import pandas as pd
import pytest
from experiments.scenario_data import plan_scenario


def names(scenario):
    return [
        f"{scenario} v1.0/{scale}_frames/{split}/{i:06d}_512_512.jpg"
        for scale in ["s1", "s8"]
        for split in ["train_set", "validation_set", "test_set"]
        for i in range(10)
    ]


def labels():
    return pd.DataFrame({"frame_id": range(10), "label": [0] * 5 + [1] * 5})


def test_source_splits_and_scale_are_explicit():
    result = plan_scenario(names("Corridors"), labels(), "Corridors", 3, 2, 2)
    assert result.groupby("split").size().to_dict() == {"test": 5, "train": 3, "val": 2}
    assert result.member.str.contains("/s1_frames/").all()
    assert not result.path.duplicated().any()
    assert result[result.split == "test"].label.tolist() == [0, 0, 0, 1, 1]


def test_target_never_contributes_training_or_validation():
    result = plan_scenario(names("Tunnel"), labels(), "Tunnel")
    assert set(result.split) == {"test"}


def test_misaligned_labels_rejected():
    with pytest.raises(ValueError, match="match"):
        plan_scenario(names("Factory"), labels().iloc[:-1], "Factory")


def test_full_corridors_scale_selection():
    from types import SimpleNamespace
    from experiments.scenario_data import s8_plan

    infos = [
        SimpleNamespace(
            filename=f"Corridors v1.0/s{scale}_frames/{split}/000000_{512 // scale}_{512 // scale}.jpg"
        )
        for scale in [1, 8]
        for split in ["train_set", "validation_set", "test_set"]
    ]
    table = pd.DataFrame({"frame_id": [0], "label": [1]})
    for scale in [1, 8]:
        planned = s8_plan(infos, table, scale=scale)
        assert len(planned) == 3
        assert planned.member.str.contains(f"/s{scale}_frames/").all()


def test_training_expansion_is_nested_and_excludes_evaluation_content():
    from experiments.scenario_data import expansion_plan

    pool = pd.DataFrame(
        [
            dict(
                scenario="Corridors",
                split="train",
                source_frame_id=i,
                frame_id=i,
                label=0,
                path=f"train/{i}.jpg",
                member="old",
                sha256=f"low-{i}",
            )
            for i in range(2600)
        ]
    )
    evaluation = pool.iloc[[650]].copy()
    evaluation["split"] = "test"
    available = pd.concat([pool, evaluation], ignore_index=True)
    base = pool.iloc[:600].copy()
    base["sha256"] = [f"high-{i}" for i in range(600)]
    large = expansion_plan(base, available, 2400)
    small = expansion_plan(base, available, 1200)
    assert len(large) == 2400 and len(small) == 1200
    assert set(small.source_frame_id) == set(
        large[large.minimum_budget <= 1200].source_frame_id
    )
    assert 650 not in set(large.source_frame_id)
    assert set(large.split) == {"train"} and (large.label == 0).all()
    assert (large[large.minimum_budget > 600].sha256 == "").all()
    assert set(large[large.minimum_budget == 600].sha256) == set(base.sha256)
    assert large.frame_id.is_unique
    bad = base.copy()
    bad.loc[0, "label"] = 1
    with pytest.raises(ValueError):
        expansion_plan(bad, available, 2400)


def test_training_growth_freezes_every_policy_before_test_scoring(
    tmp_path, monkeypatch
):
    import json, zipfile
    from types import SimpleNamespace
    from experiments import run_resolution as runner
    from experiments.runtime import sha256, write_json

    train_root = tmp_path / "training"
    dest = tmp_path / "evaluation"
    out = tmp_path / "run"
    train_root.mkdir()
    dest.mkdir()
    train = pd.DataFrame(
        [
            dict(
                scenario="Corridors",
                split="train",
                source_frame_id=i,
                frame_id=i,
                label=0,
                path=f"train/{i}.jpg",
                sha256=f"train-{i}",
                minimum_budget=600 if i < 600 else 1200 if i < 1200 else 2400,
            )
            for i in range(2400)
        ]
    )
    train.to_csv(train_root / "training_expansion.csv", index=False)
    train.iloc[:600].drop(columns="minimum_budget").to_csv(
        train_root / "manifest.csv", index=False
    )
    evaluation = pd.DataFrame(
        [
            dict(
                scenario="Corridors",
                split="val" if i < 2040 else "test",
                source_frame_id=i,
                frame_id=i,
                label=0 if i < 2040 or i % 2 == 0 else 1,
                path=f"evaluation/{i}.jpg",
                sha256=f"eval-{i}",
            )
            for i in range(20011)
        ]
    )
    evaluation.to_csv(dest / "manifest.csv", index=False)
    checkpoint = tmp_path / "base.ckpt"
    checkpoint.write_bytes(b"mock weights for control-flow test")
    reference = tmp_path / "reference.zip"
    with zipfile.ZipFile(reference, "w") as z:
        z.writestr(
            "resolution_comparison/512/scores.csv",
            evaluation.assign(score=0).to_csv(index=False),
        )
        z.writestr(
            "resolution_comparison/512/fit.json",
            json.dumps({"checkpoint_sha256": sha256(checkpoint)}),
        )
    fitted = []
    calls = []
    monkeypatch.setattr(
        runner, "check_manifest", lambda *a, **k: None
    )  # Image integrity has separate production checks.

    def fit(base, subset, root, folder, size, budget, device, batch):
        fitted.append(len(subset))
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "model.ckpt"
        path.write_bytes(str(len(subset)).encode())
        write_json(
            folder / "fit.json", dict(memory_vectors=6144, memory_bytes=37748736)
        )
        return path

    def score(frame, root, checkpoint, cache, factory, identity, chunk):
        split = frame.split.unique().tolist()
        assert len(split) == 1
        assert fitted == [600, 1200, 2400]
        if split == ["test"]:
            frozen = json.loads((out / "frozen_policies.json").read_text())
            assert set(frozen["thresholds"]) == {"600", "1200", "2400"}
            assert calls[:3] == ["val", "val", "val"]
        calls.append(split[0])
        return {
            r.frame_id: float(r.label) + r.frame_id % 100 / 1000
            for r in frame.itertuples()
        }

    monkeypatch.setattr(runner, "build_memory", fit)
    monkeypatch.setattr(runner, "score_cached", score)
    monkeypatch.setattr(
        runner, "benchmark", lambda *a, **k: dict(frames=32, throughput_fps=1)
    )
    monkeypatch.setattr(runner, "version", lambda name: "test")
    args = SimpleNamespace(
        training=train_root,
        dest=dest,
        checkpoint=checkpoint,
        reference=reference,
        output=out,
        device="cpu",
        batch=4,
    )
    runner.growth_comparison(args)
    assert calls == ["val", "val", "val", "test", "test", "test"]
    assert (
        json.loads((out / "run.json").read_text())["status"]
        == "training_growth_complete"
    )
    comparison = pd.read_csv(out / "comparison.csv")
    assert comparison.training_images.tolist() == [600, 1200, 2400]
    assert {"precision", "recall", "f1", "average_precision", "mcc"}.issubset(
        comparison.columns
    )
    train.loc[2399, "sha256"] = evaluation.iloc[0].sha256
    train.to_csv(train_root / "training_expansion.csv", index=False)
    with pytest.raises(ValueError, match="overlap"):
        runner.growth_comparison(args)


def test_image_range_retries_504_but_preserves_byte_validation(monkeypatch):
    import io
    from urllib.error import HTTPError
    from experiments import scenario_data as module

    calls = []
    waits = []

    class Response(io.BytesIO):
        status = 206
        headers = {"Content-Range": "bytes 0-2/10"}

    def request(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise HTTPError("https://example.test", 504, "timeout", {}, None)
        return Response(b"abc")

    monkeypatch.setattr(module, "urlopen", request)
    monkeypatch.setattr(module.time, "sleep", waits.append)
    assert module.fetch_range("https://example.test?download=1", 0, 2) == b"abc"
    assert len(calls) == 2 and waits == [60]


def test_archive_index_retries_transient_status_and_stops_on_403(monkeypatch):
    import io, zipfile, threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib3.util.retry import Retry
    from remotezip import RemoteIOError
    from experiments.downloads import open_zip

    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("sample.txt", "verified")
    body = data.getvalue()

    class Handler(BaseHTTPRequestHandler):
        count = 0
        failure = 504

        def log_message(self, *a):
            pass

        def do_GET(self):
            type(self).count += 1
            if self.count == 1 or self.failure == 403:
                self.send_response(self.failure)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            spec = self.headers["Range"].removeprefix("bytes=")
            left, right = spec.split("-")
            start = max(0, len(body) - int(right)) if not left else int(left)
            end = (
                len(body) - 1
                if not left or not right
                else min(int(right), len(body) - 1)
            )
            content = body[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    monkeypatch.setattr(Retry, "sleep", lambda *a, **k: None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/archive.zip"
        with open_zip(url) as archive:
            assert archive.read("sample.txt") == b"verified"
        assert Handler.count >= 2
        Handler.count = 0
        Handler.failure = 403
        with pytest.raises(RemoteIOError):
            open_zip(url)
        assert Handler.count == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
