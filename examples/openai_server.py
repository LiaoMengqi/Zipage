"""Backward-compatible wrapper.

The OpenAI-compatible server now lives in ``zipage.servers.openai`` and is
started via ``zipage-serve MODEL``.
"""

from zipage.servers.openai import build_app, main  # noqa: F401

if __name__ == "__main__":
    main()
