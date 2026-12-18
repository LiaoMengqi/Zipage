"""Shared CLI arguments for Zipage entry points."""


def add_prefix_cache_args(parser) -> None:
    parser.add_argument("--enable-prefix-cache", action="store_true")
    parser.add_argument("--enable-compressed-prefix-cache", action="store_true")


def add_score_window_arg(parser) -> None:
    parser.add_argument(
        "--score-window-tokens",
        "--query-cache-len",
        dest="score_window_tokens",
        type=int,
        default=16,
        help=(
            "Attention-score tail window in tokens "
            "(deprecated alias: --query-cache-len)"
        ),
    )
