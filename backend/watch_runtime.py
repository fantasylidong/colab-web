"""Watch one existing runtime; never launches, stops, or touches a VM's idle timer."""
import argparse
import json
import os
import re
import sys
import time
from urllib.parse import urlsplit

import httpx


def watch(base, rid, key, until, timeout):
    url = f"{base.rstrip('/')}/api/agent/runtimes/{rid}/milestones"
    deadline = time.monotonic() + timeout
    seen = set()
    with httpx.Client(headers={'Authorization': 'Bearer ' + key}, follow_redirects=False) as client:
        while time.monotonic() < deadline:
            try:
                remaining = max(0.1, deadline - time.monotonic())
                with client.stream('GET', url, timeout=min(remaining, 50)) as response:
                    response.raise_for_status()
                    if not response.headers.get('content-type', '').startswith('text/event-stream'):
                        raise ValueError('expected an SSE response')
                    for line in response.iter_lines():
                        if time.monotonic() >= deadline:
                            break
                        if not line.startswith('data:'):
                            continue
                        item = json.loads(line[5:]); event = item['event']
                        if item.get('runtime_id') != rid:
                            raise ValueError('unexpected runtime id')
                        if event not in seen:
                            print(json.dumps({k: item.get(k) for k in ('runtime_id', 'event', 'gpu_type', 'status')}), flush=True)
                            seen.add(event)
                        if event == until or event == 'running':
                            return 0
                        if event in ('error', 'stopping', 'stopped', 'deleted', 'waiting_drive_auth'):
                            return 1
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in (502, 503, 504):
                    raise
            except httpx.TransportError:
                pass  # Reattach to the SAME runtime after connection loss.
            time.sleep(max(0, min(5, deadline - time.monotonic())))
    print('Listener timeout; the runtime was not changed.', file=sys.stderr)
    return 2


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime_id')
    parser.add_argument('--base-url', default=os.getenv('BASE_URL', 'http://127.0.0.1:8000'))
    parser.add_argument('--until', choices=('allocated', 'running'), default='running')
    parser.add_argument('--timeout', type=int, default=7200, help='Listener deadline in seconds')
    args = parser.parse_args()
    base = urlsplit(args.base_url)
    if (not base.hostname or base.username or base.password or base.query or base.fragment or
            not (base.scheme == 'https' or (base.scheme == 'http' and base.hostname in ('127.0.0.1', '::1', 'localhost')))):
        parser.error('use an HTTPS base URL (HTTP allowed only on loopback)')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.runtime_id) or args.timeout < 1:
        parser.error('invalid runtime id or timeout')
    key = os.getenv('COLAB_AGENT_KEY')
    if not key:
        parser.error('set COLAB_AGENT_KEY to a read-scoped key')
    try:
        sys.exit(watch(args.base_url, args.runtime_id, key, args.until, args.timeout))
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        sys.exit(f'Listener failed: {exc}')
