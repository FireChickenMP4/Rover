import json
import os
from unittest.mock import Mock

import pytest
import torch

from rover.cache.dense import DenseKVCache
from rover.engine import Engine
from rover.runtime.types import ChunkLayerIndex, Phase, Range
from rover.storage.files import CacheFile


def test_commit_syncs_dirty_files_before_metadata(tiny_model, tmp_path, monkeypatch):
    ids = torch.tensor([[1, 2]])
    with Engine.create(tiny_model, tmp_path / "session", ids, prefill_order="layer_first") as engine:
        state = engine.state
        state.phase = Phase.PREFILLING
        for layer in range(state.num_layers):
            state.advance_prefill(ChunkLayerIndex(chunk_id=0, layer=layer, start=0, end=2))

        events = []
        monkeypatch.setattr(CacheFile, "sync", lambda file: events.append(file))
        monkeypatch.setattr(state, "save_metadata", lambda: events.append("metadata"))
        state.commit()
        assert events[-1] == "metadata"
        assert len(events) == 4
        assert set(events[:-1]) == {state._k_file, state._v_file, state._h_file}


def test_decode_sync_failure_is_retried(tiny_model, tmp_path, monkeypatch):
    session = tmp_path / "session"
    with Engine.create(tiny_model, session, torch.tensor([[1, 2]]), max_new_tokens=3, stop_after_tokens=1) as engine:
        engine.generate()
        state = engine.state
        before = (session / "metadata.json").read_bytes()
        state.advance_decode(3)
        sync = Mock(side_effect=[OSError("sync failed"), None])
        monkeypatch.setattr(state._kv_file, "sync", sync)
        with pytest.raises(OSError, match="sync failed"):
            state.commit()
        assert (session / "metadata.json").read_bytes() == before
        state.commit()
        assert sync.call_count == 2


@pytest.mark.parametrize("key", ["generated_tokens", "dynamic_state_file"])
def test_interrupted_json_write_resumes_last_commit(tiny_model, tmp_path, monkeypatch, key):
    ids = torch.tensor([[1, 2, 3]])
    session = tmp_path / "session"
    with Engine.create(tiny_model, tmp_path / "full", ids, max_new_tokens=4) as engine:
        expected = engine.generate()
    with Engine.create(tiny_model, session, ids, max_new_tokens=4, chunk_size=2, stop_after_tokens=2) as engine:
        assert engine.generate() == expected[:2]

    before = (session / "metadata.json").read_bytes()
    dump = json.dump

    def interrupt(payload, file):
        if key in payload:
            file.write("{")
            raise OSError("short write")
        dump(payload, file)

    with Engine.resume(session) as engine, monkeypatch.context() as patch:
        patch.setattr(json, "dump", interrupt)
        with pytest.raises(OSError, match="short write"):
            engine.generate()

    assert (session / "metadata.json").read_bytes() == before
    with Engine.resume(session) as engine:
        assert engine.state.generated_tokens == expected[:2]
        assert engine.state.decode_kv_tokens == 1
        assert engine.generate() == expected


def test_failed_metadata_replace_preserves_vision_state(tiny_model, tmp_path, monkeypatch):
    session = tmp_path / "session"
    replace = os.replace

    def interrupt(src, dst):
        if dst == session / "metadata.json":
            raise OSError("replace failed")
        replace(src, dst)

    with Engine.create(tiny_model, session, torch.tensor([[1, 2]])) as engine:
        monkeypatch.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="replace failed"):
            engine.state.init_vision_checkpoint(0, torch.ones(1), num_layers=1)
    with Engine.resume(session) as engine:
        assert engine.state.vision_checkpoint_count == 0


def test_pending_progress_survives_serialization_error(tiny_model, tmp_path):
    session = tmp_path / "session"
    with Engine.create(tiny_model, session, torch.tensor([[1, 2]])) as engine:
        state = engine.state
        state.save_pending_turboquant_progress([{}])
        files = set(session.iterdir())
        with pytest.raises(TypeError):
            state.save_pending_turboquant_progress([{}, {"invalid": object()}])
        assert state.load_pending_turboquant_progress() == {"completed_layers": 1, "layers": [{}]}
        assert set(session.iterdir()) == files


def test_dense_prefill_keeps_legacy_lengths_readable(tmp_path):
    legacy = {"decode_base_len": None, "lengths_file": "dense_lengths.json"}
    (tmp_path / legacy["lengths_file"]).write_text(json.dumps({"cur_len": [1]}))
    data = DenseKVCache.resolve_metadata_payload(tmp_path, legacy)
    cache = DenseKVCache(num_layers=1, kv_heads=1, max_len=2, head_dim=4, device="cpu", cache_metadata=data)
    assert cache.current_length(0) == 1
    kv = torch.ones(1, 1, 1, 4)
    cache.update_kv(Range(0, 1, 2), kv, kv)
    updated = cache.metadata_payload(tmp_path)
    assert DenseKVCache.resolve_metadata_payload(tmp_path, legacy)["cur_len"] == [1]
    assert DenseKVCache.resolve_metadata_payload(tmp_path, updated)["cur_len"] == [2]
