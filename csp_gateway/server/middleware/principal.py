"""Authenticate requests as principals from a `PrincipalStore`."""

from datetime import datetime
from secrets import token_urlsafe
from socket import gethostname
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Security
from fastapi.exceptions import WebSocketException
from fastapi.responses import RedirectResponse
from pydantic import Field, PrivateAttr
from starlette.requests import HTTPConnection
from starlette.status import HTTP_403_FORBIDDEN, WS_1008_POLICY_VIOLATION
from starlette.websockets import WebSocket

from ..settings import GatewaySettings
from ..web import GatewayWebApp
from .api_key import MountAPIKeyMiddleware
from .base import IdentityAwareMiddlewareMixin
from .hacks.api_key_middleware_websocket_fix import (
    APIKeyCookie,
    APIKeyHeader,
    APIKeyQuery,
)
from .principals import Principal, PrincipalStore, _now

__all__ = ("MountPrincipalMiddleware",)


class MountPrincipalMiddleware(MountAPIKeyMiddleware, IdentityAwareMiddlewareMixin):
    """Authenticate each request as a principal from `store`.

    A request authenticates with one of the store's API keys, in the query string or a header named
    `api_key_name`, or with the session cookie that `/auth/login` sets. The principal is available to
    routes as `request.state.principal`, and its identity dict as `request.state.identity`.
    """

    store: PrincipalStore = Field(default_factory=PrincipalStore, description="The principals and API keys to authenticate against.")
    api_key: str | list[str] | None = Field(default=None, exclude=True, description="Not used: keys come from `store`.")

    # session id -> (key id, expiry)
    _sessions: dict[str, tuple[str, datetime]] = PrivateAttr(default_factory=dict)

    @property
    def cookie_name(self) -> str:
        return self.api_key_name

    def info(self, settings: GatewaySettings) -> str:
        return f"\tLogin: http://{gethostname()}:{settings.PORT}/login"

    def _from_session(self, session_id: str | None) -> Principal | None:
        if not session_id or session_id not in self._sessions:
            return None
        key_id, expiry = self._sessions[session_id]
        if _now() >= expiry:
            self._sessions.pop(session_id, None)
            return None
        return self.store.check_key(key_id)

    def _from_token(self, token: str | None) -> Principal | None:
        result = self.store.authenticate(token) if token else None
        return result[0] if result else None

    def _resolve(self, cookie: str | None, query: str | None, header: str | None) -> Principal | None:
        return self._from_session(cookie) or self._from_token(query) or self._from_token(header)

    def _create_session(self, key_id: str) -> str:
        now = _now()
        for session_id, (_, expiry) in list(self._sessions.items()):
            if now >= expiry:
                self._sessions.pop(session_id, None)
        session_id = token_urlsafe(32)
        self._sessions[session_id] = (key_id, now + self.api_key_timeout)
        return session_id

    async def get_identity_from_credentials(
        self,
        *,
        cookies: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        query_params: dict[str, str] | None = None,
    ) -> dict[str, Any] | None:
        principal = self._resolve(
            (cookies or {}).get(self.api_key_name),
            (query_params or {}).get(self.api_key_name),
            (headers or {}).get(self.api_key_name),
        )
        return principal.identity() if principal else None

    def validate(self):
        """Return a FastAPI dependency that authenticates the request and records its principal."""
        api_key_query_security = Security(APIKeyQuery(name=self.api_key_name, auto_error=False))
        api_key_header_security = Security(APIKeyHeader(name=self.api_key_name, auto_error=False))
        api_key_cookie_security = Security(APIKeyCookie(name=self.api_key_name, auto_error=False))

        async def validate_credentials(
            conn: HTTPConnection,
            api_key_query: str = api_key_query_security,
            api_key_header: str = api_key_header_security,
            api_key_cookie: str = api_key_cookie_security,
        ) -> str:
            principal = self._resolve(api_key_cookie, api_key_query, api_key_header)
            if principal is None:
                if isinstance(conn, WebSocket):
                    raise WebSocketException(code=WS_1008_POLICY_VIOLATION, reason=self.unauthorized_status_message)
                raise HTTPException(status_code=HTTP_403_FORBIDDEN, detail=self.unauthorized_status_message)
            conn.state.principal = principal
            conn.state.identity = principal.identity()
            return principal.id

        return validate_credentials

    def rest(self, app: GatewayWebApp) -> None:
        auth_router: APIRouter = app.get_router("auth")

        @auth_router.get("/login")
        async def route_login_and_add_cookie(request: Request, token: str = ""):
            result = self.store.authenticate(token) if token else None
            if result is None:
                raise HTTPException(status_code=HTTP_403_FORBIDDEN, detail=self.unauthorized_status_message)
            # Logging in again replaces the session this browser already had
            self._sessions.pop(request.cookies.get(self.api_key_name, ""), None)
            response = RedirectResponse(url=app.root_path_url(request, "/"))
            response.set_cookie(
                self.api_key_name,
                value=self._create_session(result[1].key_id),
                domain=self.domain,
                httponly=True,
                max_age=int(self.api_key_timeout.total_seconds()),
            )
            return response

        @auth_router.get("/logout")
        async def route_logout_and_remove_cookie(request: Request):
            self._sessions.pop(request.cookies.get(self.api_key_name, ""), None)
            response = RedirectResponse(url=app.root_path_url(request, "/login"))
            response.delete_cookie(self.api_key_name, domain=self.domain)
            return response

        @auth_router.get("/whoami")
        async def route_whoami(request: Request) -> dict[str, Any]:
            return request.state.identity

        self._setup_public_routes(app)
