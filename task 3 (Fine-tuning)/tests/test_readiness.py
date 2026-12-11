import json
import pytest
from lab3 import readiness


def test_changed_dependency_lock_invalidates_setup_stamp(tmp_path,monkeypatch):
    for name in readiness.INPUTS:
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('initial',encoding='utf-8')
    monkeypatch.setattr(readiness,'validate_versions',lambda root:None)
    monkeypatch.setattr(readiness,'validate_assets',lambda root:None)
    readiness.stamp(tmp_path)
    readiness.check(tmp_path)
    (tmp_path/'requirements-local-lock.txt').write_text('changed',encoding='utf-8')
    with pytest.raises(ValueError,match='inputs changed'):readiness.check(tmp_path)


def test_missing_asset_is_not_marked_ready(tmp_path,monkeypatch):
    for name in readiness.INPUTS:
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('',encoding='utf-8')
    monkeypatch.setattr(readiness,'validate_versions',lambda root:None)
    with pytest.raises(ValueError,match='Missing model asset'):readiness.stamp(tmp_path)
    assert not (tmp_path/'.runtime/setup-state.json').exists()
