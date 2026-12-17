import os
from dataclasses import dataclass, field
from functools import partial
from secrets import compare_digest
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Settings:
    db_path: str = field(
        default_factory=partial(os.getenv, "TENSORLENS_DB", ".tensorlens/tensorlens.sqlite3")
    )
    token: str = field(default_factory=partial(os.getenv, "TENSORLENS_TOKEN", ""), repr=False)
    origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            v.strip().rstrip("/")
            for v in os.getenv("TENSORLENS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
            if v.strip() and "*" not in v
        )
    )
    web_dir: str = field(default_factory=partial(os.getenv, "TENSORLENS_WEB_DIR", "frontend/dist"))
    hosts: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            v.strip().lower()
            for v in os.getenv("TENSORLENS_ALLOWED_HOSTS", "localhost,127.0.0.1,::1").split(",")
            if v.strip() and "*" not in v
        )
    )
    disconnected_seconds: float = 65
    heartbeat_seconds: float = 10
    poll_seconds: float = 0.3


def authorized(settings, token):
    return not settings.token or compare_digest((token or "").encode(), settings.token.encode())


def origin_ok(settings, origin, url):
    if not origin or origin in settings.origins:
        return True
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    scheme = {"ws": "http", "wss": "https"}.get(url.scheme, url.scheme)
    return (
        parsed.scheme == scheme
        and parsed.netloc == url.netloc
        and not parsed.path
        and not parsed.query
        and not parsed.fragment
    )


class HostBoundary:
    """Loopback Host allowlist, including IPv6 literals; no wildcard defaults."""

    def __init__(self, app, hosts):
        self.app, self.hosts = app, frozenset(hosts)

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        from starlette.datastructures import Headers
        from starlette.responses import JSONResponse

        raw = Headers(scope=scope).get("host", "")
        try:
            url = urlsplit("//" + raw)
            ok = bool(
                url.hostname in self.hosts
                and not url.username
                and not url.password
                and not url.path
                and not url.query
                and not url.fragment
            )
            url.port
        except ValueError:
            ok = False
        if ok:
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            await JSONResponse(
                {"error": {"code": "invalid_host", "message": "Host not allowed"}}, status_code=400
            )(scope, receive, send)
