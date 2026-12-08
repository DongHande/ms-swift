# Copyright (c) ModelScope Contributors. All rights reserved.
import dataclasses
import importlib.util
import json
import sys
import tomllib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/utils/build_cached_dataset/distributed_cached_dataset.py'
STAGE3_CONFIG = SCRIPT.with_name('cached_dataset_config_deepseek_v41_flash.toml')
spec = importlib.util.spec_from_file_location('role_cached_builder', SCRIPT)
builder = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = builder
spec.loader.exec_module(builder)


@pytest.fixture
def config(monkeypatch, tmp_path):
    for name in ('DATA_SEED', 'DATASET_SHUFFLE', 'SPLIT_DATASET_RATIO', 'ROLE_LOSS_CONFIG', 'LOSS_SCALE', 'RUN_ID'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('MS_SWIFT_REPO', str(ROOT))
    example = builder.BuildConfig.from_file(SCRIPT.with_name(builder.DEFAULT_CONFIG_NAME))
    return dataclasses.replace(example, raw_shards_dir=tmp_path / 'raw')


def test_example_resolves_role_config_relative_to_toml(config):
    assert config.ms_swift_repo.resolve() == ROOT
    assert config.role_loss_config == SCRIPT.with_name('role_loss_config_sft0_equiv.json')
    assert config.loss_scale == 'role'
    assert config.materialize_role_weights


@pytest.mark.parametrize('changes', [
    {'data_seed': 42},
    {'dataset_shuffle': False},
    {'split_dataset_ratio': 0.1},
    {'max_length': 1024},
    {'agent_template': 'hermes'},
])
def test_fingerprint_changes_with_training_semantics(config, changes):
    assert config.build_fingerprint != dataclasses.replace(config, **changes).build_fingerprint


def test_fingerprint_tracks_role_config_contents(config, tmp_path):
    path = tmp_path / 'role.json'
    path.write_text(config.role_loss_config.read_text())
    first = dataclasses.replace(config, role_loss_config=path).build_fingerprint
    data = json.loads(path.read_text())
    data['assistant_weights']['answer'] = 0.25
    path.write_text(json.dumps(data))
    second = dataclasses.replace(config, role_loss_config=path).build_fingerprint
    assert first != second


def test_cached_shard_rejects_missing_or_mismatched_manifest(config, tmp_path):
    assert not config.cached_shard_is_ready(tmp_path)
    (tmp_path / '_SUCCESS').touch()
    with pytest.raises(SystemExit, match='缺少构建指纹'):
        config.cached_shard_is_ready(tmp_path)
    manifest = tmp_path / 'build_manifest.json'
    manifest.write_text(json.dumps({'build_fingerprint': 'old'}))
    with pytest.raises(SystemExit, match='指纹不一致'):
        config.cached_shard_is_ready(tmp_path)
    manifest.write_text(json.dumps({'build_fingerprint': config.build_fingerprint}))
    assert config.cached_shard_is_ready(tmp_path)


@pytest.mark.parametrize('host', ['-oProxyCommand=bad', 'host/name', 'host;command', 'host with spaces'])
def test_worker_hosts_reject_option_and_path_injection(config, tmp_path, host):
    path = tmp_path / 'hosts.txt'
    path.write_text(host)
    launcher = builder.RemoteWorkerLauncher(dataclasses.replace(config, ip_file=path))
    with pytest.raises(SystemExit, match='invalid worker host'):
        launcher.read_hosts()


def test_worker_hosts_accept_names_and_addresses(config, tmp_path):
    path = tmp_path / 'hosts.txt'
    path.write_text('# comment\nworker-1.example.org\n192.0.2.1\n2001:db8::1\n')
    launcher = builder.RemoteWorkerLauncher(dataclasses.replace(config, ip_file=path))
    assert launcher.read_hosts() == ['worker-1.example.org', '192.0.2.1', '2001:db8::1']


def test_runtime_preserves_cudnn_path(config, monkeypatch):
    monkeypatch.setenv('LD_LIBRARY_PATH', '/existing/lib')
    updated = dataclasses.replace(config, cuda_fallback_ld_path='/configured/cudnn/lib')
    values = updated.runtime_env_for_worker()
    assert values['LD_LIBRARY_PATH'] == '/configured/cudnn/lib:/existing/lib'


def test_fingerprint_covers_agent_and_template_implementations(config):
    hashes = config.build_metadata['ms_swift_source_hashes']
    assert 'swift/agent_template/base.py' in hashes
    assert 'swift/agent_template/hermes.py' in hashes
    assert 'swift/template/register.py' in hashes
    assert 'swift/dataset/preprocessor/core.py' in hashes
    assert 'requirements/framework.txt' in hashes


def test_stage3_loads_explicit_thinking_options():
    config = builder.BuildConfig.from_file(STAGE3_CONFIG)
    assert config.thinking_export_options == {'add_non_thinking_prefix': True, 'enable_thinking': True}


@pytest.mark.parametrize('name', builder.THINKING_EXPORT_OPTIONS)
def test_thinking_options_fingerprint_distinguishes_unset_true_and_false(config, name):
    assert config.thinking_export_options == {}
    assert name not in config.build_metadata
    enabled = dataclasses.replace(config, **{name: True})
    disabled = dataclasses.replace(config, **{name: False})
    assert enabled.build_metadata[name] is True
    assert disabled.build_metadata[name] is False
    assert len({config.build_fingerprint, enabled.build_fingerprint, disabled.build_fingerprint}) == 3


@pytest.mark.parametrize('name', builder.THINKING_EXPORT_OPTIONS)
@pytest.mark.parametrize('value', ['"false"', '0'])
def test_thinking_options_require_toml_boolean(tmp_path, name, value):
    path = tmp_path / 'bad.toml'
    assert tomllib.loads(STAGE3_CONFIG.read_text())['export'][name] is True
    path.write_text(STAGE3_CONFIG.read_text().replace(f'{name} = true', f'{name} = {value}'))
    with pytest.raises(ValueError, match=rf'export\.{name} must be a boolean'):
        builder.BuildConfig.from_file(path)


@pytest.mark.parametrize('options', [
    {},
    {'add_non_thinking_prefix': True, 'enable_thinking': True},
    {'add_non_thinking_prefix': False, 'enable_thinking': False},
    {'enable_thinking': False},
])
def test_shard_export_only_passes_explicit_thinking_options(config, tmp_path, monkeypatch, options):
    config = dataclasses.replace(
        config, cached_shards_dir=tmp_path / 'cached', local_work_root=tmp_path / 'local',
        materialize_role_weights=False, **options)
    config.raw_shards_dir.mkdir()
    (config.raw_shards_dir / f'{builder.shard_name(0)}.jsonl').write_text('{}\n')
    monkeypatch.setenv('MODELSCOPE_CACHE', str(tmp_path / 'modelscope'))
    commands = []
    shard = builder.CachedShardBuilder(config, SimpleNamespace(phase=lambda *args, **kwargs: nullcontext()))
    monkeypatch.setattr(shard, '_run_with_heartbeat', lambda command, *_: commands.append(command))
    monkeypatch.setattr(shard, '_copy_to_shared', lambda *_: None)
    shard.build(0)
    [command] = commands
    for name in builder.THINKING_EXPORT_OPTIONS:
        flag = f'--{name}'
        if name in options:
            assert command.count(flag) == 1
            assert command[command.index(flag) + 1] == str(options[name]).lower()
        else:
            assert flag not in command
