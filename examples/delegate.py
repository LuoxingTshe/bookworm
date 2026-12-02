"""Safe subprocess delegation. Usage: python examples/delegate.py /workspace 'claim' [support|oppose|neutral]."""
import json
import subprocess
import sys


def delegate(workspace: str, claim: str, stance: str = 'support') -> dict:
    result = subprocess.run(
        [sys.executable, '-m', 'bookworm', '--home', workspace, '--quiet', 'task'],
        input=json.dumps({'claims': [claim], 'stance': stance, 'tier': 'quick'}),
        text=True, capture_output=True, check=False,
    )
    payload = json.loads(result.stdout)
    # Exit 3/130 can contain usable partial results; exit 4 means 无法检索到可引用文献 (the run is still saved).
    # Never replace them with an empty corpus.
    return {'exit_code': result.returncode, 'result': payload}


if __name__ == '__main__':
    if len(sys.argv) not in (3, 4):
        raise SystemExit("Usage: delegate.py WORKSPACE CLAIM [support|oppose|neutral]")
    print(json.dumps(delegate(*sys.argv[1:]), ensure_ascii=False))
