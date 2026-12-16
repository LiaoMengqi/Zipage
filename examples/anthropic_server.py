"""Backward-compatible wrapper.

The Anthropic-compatible server now lives in ``zipage.servers.anthropic`` and is
started via the ``zipage-serve`` CLI (``zipage-serve MODEL``).
"""

from zipage.servers.anthropic import build_app, main  # noqa: F401

if __name__ == "__main__":
    main()
