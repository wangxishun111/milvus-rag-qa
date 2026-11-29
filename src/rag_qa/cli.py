"""命令行入口：索引构建、单次提问、交互式对话。"""

from __future__ import annotations

import argparse
import sys

from .config import Settings
from .pipeline import RagPipeline


def _print_banner(settings: Settings) -> None:
    print("=" * 60)
    print("Milvus 混合检索 RAG 问答助手")
    print("=" * 60)
    print(settings.describe())
    print("=" * 60)


def cmd_index(settings: Settings, rebuild: bool) -> int:
    pipeline = RagPipeline(settings)
    pipeline.build_index(rebuild=rebuild)
    return 0


def cmd_ask(settings: Settings, question: str, verbose: bool) -> int:
    pipeline = RagPipeline(settings)
    result = pipeline.ask(question)
    _print_answer(result, verbose=verbose)
    return 0


def cmd_chat(settings: Settings, verbose: bool) -> int:
    _print_banner(settings)
    print("输入问题后回车提问，输入 exit / quit 退出。\n")

    pipeline = RagPipeline(settings)
    while True:
        try:
            question = input("问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return 0

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            return 0

        try:
            result = pipeline.ask(question)
            _print_answer(result, verbose=verbose)
        except Exception as exc:
            print(f"\n发生错误：{exc}")

    return 0


def _print_answer(result, verbose: bool) -> None:
    print("\n[回答]")
    print(result.answer)
    if result.sources:
        print("\n[引用来源]")
        for source in result.sources:
            print(f"  - {source['filename']} (版本 {source['version']})")
    if verbose:
        print(f"\n[路由] {result.route}")
        print(f"[上下文]\n{result.context}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-qa",
        description="Milvus 混合检索 RAG 问答助手",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="打印检索路由与上下文")

    subparsers = parser.add_subparsers(dest="command")

    index_parser = subparsers.add_parser("index", help="构建或增量同步索引")
    index_parser.add_argument("--rebuild", action="store_true", help="强制全量重建")

    ask_parser = subparsers.add_parser("ask", help="单次提问")
    ask_parser.add_argument("question", help="问题内容")

    subparsers.add_parser("chat", help="交互式对话（默认）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.load()

    if args.command == "index":
        return cmd_index(settings, rebuild=args.rebuild)
    if args.command == "ask":
        return cmd_ask(settings, args.question, verbose=args.verbose)
    if args.command == "chat":
        return cmd_chat(settings, verbose=args.verbose)

    # 未指定子命令时进入交互模式，同时兼容 `rag-qa "问题"` 的直连用法
    if argv is None and len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        return cmd_ask(settings, " ".join(sys.argv[1:]), verbose=args.verbose)

    return cmd_chat(settings, verbose=args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
