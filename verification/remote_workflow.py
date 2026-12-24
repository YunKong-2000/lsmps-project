"""Offline integration test. Uses a temporary checkout and a loopback SSH stub."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

PROJECT = Path(__file__).resolve().parents[1]


def check(tmp):
    mac, remote, data = tmp/'mac', tmp/'server', tmp/'data'
    for path in (mac, remote):
        shutil.copytree(PROJECT/'scripts', path/'scripts')
    (mac/'remote.local').write_text(
        f'LSMPS_HOST=offline\nLSMPS_REPO={remote}\nLSMPS_RESULTS={data}\nLSMPS_INTERVAL=1\n')
    # Both ssh and the actual rsync remote shell can only target this fixture.
    ssh = tmp/'ssh'
    ssh.write_text("""#!/bin/bash
set -eu
while [[ $1 == -o ]]; do shift 2; done
[[ $1 == offline ]] || exit 99
shift
exec /bin/bash -c "$*"
""")
    ssh.chmod(0o700)
    env = dict(os.environ, PATH=str(tmp)+os.pathsep+os.environ['PATH'])
    def run(*cmd, expect=0, cwd=mac):
        r = subprocess.run(cmd, cwd=cwd, env=env, text=True, timeout=25,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if r.returncode != expect:
            raise RuntimeError(f'{cmd}: {r.returncode}, expected {expect}\n{r.stdout}')
    (remote/'CMakeLists.txt').write_text(
        'cmake_minimum_required(VERSION 3.15)\nproject(test NONE)\n'
        'add_custom_target(ok ALL COMMAND ${CMAKE_COMMAND} -E echo build-ok)\n')
    run('git', 'init', '-q', cwd=remote)
    run('git', 'add', 'scripts', 'CMakeLists.txt', cwd=remote)
    run('git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
        '-c', 'commit.gpgsign=false', 'commit', '-qm', 'fixture', cwd=remote)
    run('scripts/remote_build.sh')
    local = mac/'results'
    assert 'build-ok' in next(local.glob('_build/*/build.log')).read_text()
    arg = "sample 'with spaces' $HOME"
    run('scripts/remote_run.sh', 'ok', 'bash', '-c',
        'echo "$1"; cd "$LSMPS_OUTPUT_DIR"; echo 1 > probe.csv; '
        'echo vtp > step.vtp; echo private > .hidden.log; echo checkpoint > file.bin; '
        'echo matrix > A.mtx; echo edges > neighbors.csv',
        'job', arg)
    folder = next((local/'ok').iterdir())
    assert (folder/'run.log').read_text().strip() == arg
    assert (folder/'probe.csv').read_text() == '1\n'
    assert not (folder/'step.vtp').exists()
    assert not (folder/'.hidden.log').exists()
    assert len((folder/'commit.txt').read_text().strip()) >= 40
    (folder/'local.txt').write_text('keep')
    assert not (folder/'A.mtx').exists() and not (folder/'neighbors.csv').exists()
    run('scripts/sync_results.sh', 'ok', '--fields', '--ppe')
    assert (folder/'A.mtx').exists() and (folder/'neighbors.csv').exists()
    assert (folder/'step.vtp').exists() and (folder/'local.txt').exists()
    assert not (folder/'file.bin').exists()
    run('scripts/remote_run.sh', 'fail', 'bash', '-c', 'echo failure >&2; exit 7', expect=7)
    assert 'failure' in next(local.glob('fail/*/run.log')).read_text()
    run('scripts/sync_results.sh', '../forbidden', expect=2)
    print('PASS: CMake fixture, run, quoting, filters, local retention, failure status, path guard')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir='/private/tmp' if Path('/private/tmp').is_dir() else '/tmp') as temp:
        check(Path(temp))
