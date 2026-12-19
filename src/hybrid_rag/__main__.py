"""Run the FastAPI demo server: python -m hybrid_rag."""

from hybrid_rag.config import get_settings


def main() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run("hybrid_rag.api:app", host=settings.host, port=settings.port, reload=False)


if __name__ == "__main__":
    main()
