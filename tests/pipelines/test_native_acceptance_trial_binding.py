import json
import pytest
from smii.pipelines.native_acceptance import run_bounded, _file_hash, _check_expected_inputs


@pytest.mark.parametrize('changed', ['body', 'receipt', 'archive', 'scope', None])
def test_reviewed_trial_worker_preflight(tmp_path, changed):
    paths = {name: tmp_path / name for name in ('body', 'receipt', 'archive')}
    for name, path in paths.items():
        path.write_text(name)
    expected = tuple(_file_hash(paths[name]) for name in ('body', 'receipt', 'archive'))
    if changed in paths:
        paths[changed].write_text('substitution')
    scope = 'synthetic' if changed == 'scope' else 'personal_asset'
    case = tmp_path / 'case.py'
    case.write_text('def build_case(root):\n    return '+repr(dict(
        scope=scope, authorized_body_path=str(paths['body']),
        body_receipt_path=str(paths['receipt']), archive=str(paths['archive'])))+'\n')
    out = tmp_path / 'output'
    assert run_bounded(case, out, timeout_s=90, expected=expected) == 1
    result = json.loads((out / 'checkpoint.json').read_text())
    assert result['phase'] == 'error' and result['failed_phase'] == 'load_case'
    if changed == 'scope':
        assert 'personal_asset scope' in result['message']
    elif changed is None:
        assert 'explicit manufacturing policy' in result['message']
    else:
        assert f'Reviewed trial {changed} bytes differ' in result['message']
    assert not (out / 'selected').exists()


def test_invalid_review_roster_refuses_before_execution(tmp_path):
    case = tmp_path / 'case.py'
    case.write_text('raise AssertionError("unexpected case execution")\n')
    out = tmp_path / 'output'
    with pytest.raises(ValueError, match='SHA256'):
        run_bounded(case, out, expected=('x',))
    assert not out.exists()
    with pytest.raises(ValueError, match='SHA256'):
        _check_expected_inputs('personal_asset', None, None, None, ())
