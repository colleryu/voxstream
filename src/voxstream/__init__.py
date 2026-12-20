from __future__ import annotations


def main() -> None:
    import uvicorn

    from .config import get_settings

    settings = get_settings()
    uvicorn.run(
        "voxstream.app:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
    )


__all__ = ["main"]
