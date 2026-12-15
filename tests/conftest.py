import pytest

_LEGACY_PRINT_ONLY = {
    "test_attention_score.py",
    "test_compress.py",
    "test_compress_score.py",
    "test_global_score.py",
    "test_lightning_redudancy.py",
    "test_redudancy_hf.py",
    "test_redudancy_paged.py",
    "test_store_query.py",
    "test_window_mask.py",
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.path.name in _LEGACY_PRINT_ONLY:
            item.add_marker(
                pytest.mark.skip(
                    reason="legacy print-only debug script; covered by assertion-based tests"
                )
            )
