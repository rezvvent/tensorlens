"""TensorLens local server and read-only inspection commands."""

from __future__ import annotations

import argparse
import importlib.util
import ipaddress
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.lower() == "localhost"


def _get(endpoint: str, suffix: str, token: str | None):
    url = urlsplit(endpoint)
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise ValueError("Endpoint must be an HTTP(S) URL without credentials, query, or fragment.")
    if token and url.scheme != "https" and not _loopback(url.hostname):
        raise ValueError("Use HTTPS before sending a token to a remote endpoint.")
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(endpoint.rstrip("/") + "/api/v1/" + suffix, headers=headers)
    with build_opener(_NoRedirect).open(request, timeout=4) as response:
        return json.load(response)


def _parser():
    parser = argparse.ArgumentParser(prog="tensorlens", description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--endpoint", default=os.environ.get("TENSORLENS_ENDPOINT", "http://127.0.0.1:8765"))
    common.add_argument(
        "--token",
        default=os.environ.get("TENSORLENS_TOKEN"),
        help="Bearer token; prefer TENSORLENS_TOKEN to avoid shell history.",
    )
    cmds = parser.add_subparsers(dest="command", required=True)
    serve = cmds.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--db", default=os.environ.get("TENSORLENS_DB", "tensorlens.db"))
    serve.add_argument(
        "--token",
        default=os.environ.get("TENSORLENS_TOKEN"),
        help="Required for non-loopback hosts; prefer TENSORLENS_TOKEN.",
    )
    serve.add_argument("--web-dir", default=os.environ.get("TENSORLENS_WEB_DIR"))
    cmds.add_parser("doctor", parents=[common])
    cmds.add_parser("status", parents=[common])
    cmds.add_parser("projects", parents=[common])
    runs = cmds.add_parser("runs", parents=[common])
    runs.add_argument("--project")
    runs.add_argument("--limit", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        if not 1 <= args.port <= 65535:
            parser.error("--port must be in 1..65535")
        if not _loopback(args.host) and not (args.token or "").strip():
            parser.error("Remote listening requires TENSORLENS_TOKEN and TLS at your reverse proxy.")
        try:
            import uvicorn
        except ImportError:
            print("Install tensorlens[server] to start the API.", file=sys.stderr)
            return 2
        os.environ["TENSORLENS_DB"] = args.db
        if args.token:
            os.environ["TENSORLENS_TOKEN"] = args.token
        if args.web_dir:
            web = Path(args.web_dir).resolve()
            if not (web / "index.html").is_file():
                parser.error("--web-dir must contain the built index.html")
            os.environ["TENSORLENS_WEB_DIR"] = str(web)
        uvicorn.run("app.main:app", host=args.host, port=args.port, proxy_headers=False, ws_max_size=16_384)
        return 0
    rest = {"doctor": "health", "status": "health", "projects": "projects", "runs": "runs"}[args.command]
    if args.command == "runs":
        params = {k: getattr(args, k) for k in ("project", "limit") if getattr(args, k) is not None}
        if params:
            rest += "?" + urlencode(params)
    health = None
    issue = None
    try:
        health = _get(args.endpoint, rest, args.token)
    except HTTPError as exc:
        issue = f"API returned HTTP {exc.code}."
    except (OSError, URLError, ValueError) as exc:
        issue = str(exc)
    if args.command == "doctor":
        modules = {
            name: importlib.util.find_spec(name) is not None
            for name in ("torch", "pydantic", "numpy", "psutil", "fastapi", "sqlalchemy", "pynvml")
        }
        print(
            json.dumps(
                {"python": sys.version.split()[0], "modules": modules, "api": health, "api_error": issue},
                indent=2,
            )
        )
    elif issue is None:
        print(json.dumps(health, indent=2, ensure_ascii=False))
    else:
        print(issue, file=sys.stderr)
    return int(issue is not None)


if __name__ == "__main__":
    raise SystemExit(main())
