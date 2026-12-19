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


def compression_from_args(args):
    from zipage.config import CompressionConfig

    return CompressionConfig(
        score_window_tokens=args.score_window_tokens,
        use_global_score=args.use_global_score,
        decay_factor=args.decay_factor,
        max_norm=args.max_norm,
        use_redundancy=args.use_redundancy,
        linear_redundancy=getattr(args, "linear_redundancy", True),
        lightning_redundancy=args.lightning_redundancy,
        redundancy_block_size=getattr(args, "redundancy_block_size", 0),
        redundancy_lambda=args.redundancy_lambda,
        redundancy_temperature=args.redundancy_temperature,
        enable_pooling=args.enable_pooling,
        continues_pooling=args.continues_pooling,
        use_attention_sink=args.use_attention_sink,
        sink_len=args.sink_len,
        layer_stride=args.layer_stride,
    )
