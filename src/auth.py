"""Optional Bearer-token auth.

If MEMORY_AUTH_TOKEN is unset, auth is disabled and every request passes.
No real verification logic yet — wiring only.
"""

import os

from fastapi import Header, HTTPException, status


async def require_auth(authorization: str | None = Header(default=None)) -> None:
    token = os.getenv("MEMORY_AUTH_TOKEN")
    if not token:
        return  # auth disabled
    expected = f"Bearer {token}"
    if authorization != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing Authorization header",
        )
