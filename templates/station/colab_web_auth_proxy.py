#!/usr/bin/env python3
"""Colab Web auth proxy: puts an API key in front of a local service that has no auth of its own.

Many inference servers (Ollama, Xinference with auth disabled, Gradio demos...) trust anyone who can
reach their port. This proxy listens on the public-facing port, checks the key, and relays HTTP
(streamed both ways, so SSE and audio work) and WebSocket traffic to the keyless upstream.

Accepted credentials: ``Authorization: Bearer <key>``, ``x-api-key: <key>``, or the ``cw_token``
cookie, which a browser obtains by opening ``/?cw_token=<key>`` once.

    python colab_web_auth_proxy.py --listen-port 11434 --upstream http://127.0.0.1:11444 \
        --open-path /health            # key is read from $CW_PROXY_API_KEY
"""
import argparse
import asyncio
import hmac
import json
import os

from aiohttp import ClientSession, ClientTimeout, TCPConnector, WSMsgType, web

COOKIE_NAME = "cw_token"
HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}
# Never hand the gateway credential to the upstream.
STRIP_REQUEST = HOP_BY_HOP | {"authorization", "x-api-key"}


def _presented_keys(request):
    auth = request.headers.get("Authorization", "")
    yield auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    yield request.headers.get("x-api-key", "")
    yield request.cookies.get(COOKIE_NAME, "")
    yield request.query.get(COOKIE_NAME, "")


def _authorized(request, api_key):
    expected = api_key.encode("utf-8")
    return any(
        candidate and hmac.compare_digest(candidate.encode("utf-8"), expected)
        for candidate in _presented_keys(request)
    )


def _is_open(path, open_paths):
    """Exact match, or prefix match for entries written with a trailing slash (e.g. "/static/")."""
    return any(path == p or (len(p) > 1 and p.endswith("/") and path.startswith(p)) for p in open_paths)


def _unauthorized():
    body = {
        "error": {
            "message": "Invalid or missing API key (send 'Authorization: Bearer <key>').",
            "type": "invalid_request_error",
            "code": "invalid_api_key",
        }
    }
    return web.Response(
        status=401,
        text=json.dumps(body),
        content_type="application/json",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def _relay_websocket(request, session, target_url, headers):
    client_ws = web.WebSocketResponse()
    await client_ws.prepare(request)
    try:
        async with session.ws_connect(target_url, headers=headers) as upstream_ws:

            async def pump(source, sink):
                async for msg in source:
                    if msg.type == WSMsgType.TEXT:
                        await sink.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await sink.send_bytes(msg.data)
                    else:
                        break

            tasks = [
                asyncio.ensure_future(pump(client_ws, upstream_ws)),
                asyncio.ensure_future(pump(upstream_ws, client_ws)),
            ]
            _done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
    finally:
        await client_ws.close()
    return client_ws


async def handle(request):
    app = request.app
    api_key, upstream, open_paths = app["api_key"], app["upstream"], app["open_paths"]

    if not _is_open(request.path, open_paths) and not _authorized(request, api_key):
        return _unauthorized()

    # Browser bootstrap: /?cw_token=<key> stores the key in a cookie and drops it from the URL.
    if request.method == "GET" and COOKIE_NAME in request.query:
        clean_query = {k: v for k, v in request.query.items() if k != COOKIE_NAME}
        response = web.Response(status=302, headers={"Location": str(request.rel_url.with_query(clean_query))})
        response.set_cookie(COOKIE_NAME, api_key, httponly=True, samesite="Lax", max_age=86400)
        return response

    target_url = upstream + request.path_qs
    headers = {k: v for k, v in request.headers.items() if k.lower() not in STRIP_REQUEST}
    session = app["session"]

    if request.headers.get("Upgrade", "").lower() == "websocket":
        ws_headers = {k: v for k, v in headers.items() if not k.lower().startswith("sec-websocket")}
        return await _relay_websocket(request, session, target_url, ws_headers)

    try:
        upstream_resp = await session.request(
            request.method,
            target_url,
            headers=headers,
            data=request.content if request.can_read_body else None,
            allow_redirects=False,
        )
    except Exception as exc:  # upstream down / still booting
        return web.Response(
            status=502,
            text=json.dumps({"error": {"message": f"Upstream unavailable: {exc}", "type": "upstream_error"}}),
            content_type="application/json",
        )

    try:
        response = web.StreamResponse(status=upstream_resp.status, reason=upstream_resp.reason)
        for key, value in upstream_resp.headers.items():
            if key.lower() not in HOP_BY_HOP:
                response.headers.add(key, value)
        await response.prepare(request)
        async for chunk in upstream_resp.content.iter_any():
            await response.write(chunk)
        await response.write_eof()
        return response
    finally:
        upstream_resp.release()


async def _on_startup(app):
    app["session"] = ClientSession(
        timeout=ClientTimeout(total=None, sock_connect=10),
        connector=TCPConnector(limit=0),
        auto_decompress=False,  # relay bytes exactly as the upstream encoded them
    )


async def _on_cleanup(app):
    await app["session"].close()


def build_app(api_key, upstream, open_paths=()):
    app = web.Application(client_max_size=1024**3)
    app["api_key"] = api_key
    app["upstream"] = upstream.rstrip("/")
    app["open_paths"] = tuple(open_paths)
    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)
    app.router.add_route("*", "/{tail:.*}", handle)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, required=True)
    parser.add_argument("--upstream", required=True, help="e.g. http://127.0.0.1:11444")
    parser.add_argument("--open-path", action="append", default=[], help="path served without a key")
    args = parser.parse_args()

    api_key = os.environ.get("CW_PROXY_API_KEY", "")
    if not api_key:
        raise SystemExit("CW_PROXY_API_KEY is empty: refusing to start an unprotected proxy.")
    web.run_app(
        build_app(api_key, args.upstream, args.open_path),
        host=args.listen_host,
        port=args.listen_port,
        print=lambda *_: print(f"auth proxy listening on {args.listen_host}:{args.listen_port}", flush=True),
    )


if __name__ == "__main__":
    main()
