from types import SimpleNamespace

import numpy as np
import pytest
import torch

import train


def fixture():
    rng = np.random.default_rng(12)
    def dataset(n):
        return tuple(rng.normal(size=(n, *shape)).astype(np.float32) for shape in [(48, 2), (6,), (36, 2)])
    return dataset(8), dataset(4)


def test_epoch_resume_is_identical(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    args = SimpleNamespace(seeds=[42, 123], epochs=2, batch=4)
    config = dict(seeds=args.seeds, epochs=args.epochs, batch=args.batch, splits={'train': 'toy'})
    dataset, validation = fixture()
    full = tmp_path / 'full'
    full.mkdir()
    monkeypatch.setattr(train, 'ROOT', full)
    progress = train.open_progress(config, False)
    model, records = train.train_net('tcn', dataset, validation, 1., args, 'cpu', progress)
    resumed = tmp_path / 'resumed'
    resumed.mkdir()
    monkeypatch.setattr(train, 'ROOT', resumed)
    progress = train.open_progress(config, False)
    commit = train.checkpoint
    def interrupt(state):
        commit(state)
        if state['networks']['tcn']['next_epoch'] == 1:
            raise InterruptedError('simulated stop after committing epoch 1')
    monkeypatch.setattr(train, 'checkpoint', interrupt)
    with pytest.raises(InterruptedError):
        train.train_net('tcn', dataset, validation, 1., args, 'cpu', progress)
    monkeypatch.setattr(train, 'checkpoint', commit)
    state = train.open_progress(config, True)
    assert state['networks']['tcn']['next_epoch'] == 1
    restarted, restarted_records = train.train_net('tcn', dataset, validation, 1., args, 'cpu', state)
    assert restarted_records == records
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, restarted.state_dict()[k], atol=0, rtol=0)
    completed = train.open_progress(config, True)
    assert completed['networks']['tcn']['seed_index'] == len(args.seeds)
    _, completed_records = train.train_net('tcn', dataset, validation, 1., args, 'cpu', completed)
    assert completed_records == records
    with pytest.raises(ValueError, match='configuration or split'):
        train.open_progress({**config, 'splits': {'train': 'changed'}}, True)


def test_failed_atomic_write_retains_previous_value(tmp_path):
    path = tmp_path / 'value.json'
    train.atomic_write(path, lambda file: file.write(b'original'))
    def fail(file):
        file.write(b'partial')
        raise InterruptedError('simulated interruption')
    with pytest.raises(InterruptedError):
        train.atomic_write(path, fail)
    assert path.read_bytes() == b'original'
    train.atomic_write(path, lambda file: file.write(b'complete'))
    assert path.read_bytes() == b'complete'
