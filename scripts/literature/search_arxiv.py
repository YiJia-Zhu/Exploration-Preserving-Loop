#!/usr/bin/env python3
"""Search arXiv for papers related to docs/rad_opd_current_plan.md."""

import argparse
from datetime import date, datetime, timezone
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree


API_URL = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
OPENSEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"
REQUEST_INTERVAL = 3
ARXIV_REQUEST_LINE_LIMIT = 4094
CAT_FILTER = "(cat:cs.CL OR cat:cs.LG OR cat:cs.AI OR cat:cs.DC)"


def title_only(*phrases):
    return "(" + " OR ".join(f'ti:"{phrase}"' for phrase in phrases) + ")"


def title_or_abstract(*phrases):
    terms = [f'{field}:"{phrase}"' for phrase in phrases for field in ("ti", "abs")]
    return "(" + " OR ".join(terms) + ")"


# API 端精简硬排除，仅匹配标题。
EXCLUDE_TITLE = title_only(
    "diffusion", "image", "video", "audio", "speech", "vision-language",
    "multimodal", "VLM", "3D", "robotics", "autonomous", "embodied",
    "dataset distillation", "graph", "federated", "recommender",
    "object detection", "segmentation", "point cloud", "time series",
    "unlearning", "watermark", "backdoor", "molecule", "protein", "quantum",
)

LANGUAGE_MODELS = title_or_abstract(
    "language model", "language models", "LLM", "LLMs",
    "reasoning models", "thinking models",
)
LOOPED = title_or_abstract(
    "looped language models", "looped language model", "looped LMs",
    "looped models", "looped model",
    "looped transformers", "looped transformer",
    "recurrent depth", "depth recurrence", "depth-recurrent",
    "recursive transformers", "recursive depths", "Mixture-of-Recursions",
    "universal transformer", "LoopFormer", "Ouro", "Huginn",
)
KV_CACHE = title_or_abstract(
    "ragged KV", "KV cache", "key-value cache", "KV reuse", "cache reuse",
    "KV share", "KV sharing", "KV replay", "cache consistency",
    "KV cache absence", "missing KV", "stale KV", "state propagation",
    "recursion-wise caching", "depth-asynchronous",
)
EARLY_EXIT = title_or_abstract(
    "early exit", "early exiting", "adaptive depth", "dynamic depth",
    "depth-adaptive", "adaptive computation", "depth routing",
    "halting", "variable depth", "layer skipping", "earlier predictions",
)
ON_POLICY = title_or_abstract(
    "on-policy distillation", "on-policy knowledge distillation",
    "on-policy self-distillation", "on-policy self distillation",
    "on-policy internal self-distillation", "cross-loop on-policy distillation",
    "Generalized Knowledge Distillation", "OPSD", "OISD", "LoOPSD",
)
DISTILLATION = title_or_abstract(
    "distillation", "self-distillation", "cross-loop distillation",
    "full-depth teacher", "internal self-distillation", "earlier predictions",
)

TOPICS = {
    "ragged-kv": (
        "Ragged KV、早退缓存缺失与浅轮复用误差",
        f"(({LOOPED} OR {EARLY_EXIT}) AND {KV_CACHE} AND {LANGUAGE_MODELS}) OR "
        + title_or_abstract("ragged KV", "KV cache absence", "recursion-wise caching")
        + " OR "
        + title_only(
            "Enabling Dynamic Computation in Looped LMs",
            "Shallow Queries, Mature Values",
            "Late Entry in Looped Language Models",
            "Where KV-Cache Error Lives in Looped Language Models",
            "River-LLM",
            "Mixture-of-Recursions",
        ),
    ),
    "loop-distillation": (
        "循环/深浅同源教师与在策略自蒸馏",
        f"({LOOPED} AND {DISTILLATION}) OR "
        f"({ON_POLICY} AND " + title_or_abstract("intermediate layer", "shallow", "early exit", "looped") + ") OR "
        + title_only(
            "LoopOPD",
            "Recurrent Self-Improvement",
            "Learning to Use Earlier Predictions in Looped Models",
            "OISD",
            "Self-Distilled Reasoner",
            "The Teacher Is Already Inside",
        ),
    ),
    "adaptive-depth": (
        "Token 级动态早退、退出门控与深度批调度",
        f"({LOOPED} AND {EARLY_EXIT}) OR "
        + title_only(
            "Do Halting Heads Really Save Compute",
            "Continuous Depth Batching",
            "Depth-adaptive Inference of Looped Language Models",
            "Mixture-of-Recursions",
            "LayerSkip",
            "Confident Adaptive Language Modeling",
            "SkipDecode",
        ),
    ),
    "kv-replay": (
        "可微 KV 重放、跨轮一致性与浅轮梯度穿透",
        f"(({LOOPED} OR {EARLY_EXIT}) AND {KV_CACHE} AND "
        + title_or_abstract(
            "differentiable", "backpropagation", "gradient", "replay", "KV replay",
            "cache consistency", "KV mismatch", "train-test mismatch",
            "training-inference mismatch", "cache errors", "mature values",
            "cross-iteration", "depth reusable",
        )
        + ") OR "
        + title_only(
            "Where KV-Cache Error Lives in Looped Language Models",
            "Architectures and KV Replay for Depth-Recurrent Language Models",
            "Agreement rather than normalisation keeps depth reusable",
            "LoopVQ",
        ),
    ),
    "compute-budget": (
        "单模型可变计算、随机阈值与深度-精度帕累托曲线",
        f"(({LOOPED} OR {ON_POLICY}) AND {LANGUAGE_MODELS} AND "
        + title_or_abstract(
            "compute budget", "variable compute", "decode depth", "test-time compute",
            "inference-time compute", "budget-conditioned", "compute-accuracy",
            "Pareto", "anytime", "random depth", "stochastic depth",
            "exit threshold", "reasoning budget", "compute allocation",
        )
        + ")",
    ),
    "opd-stability": (
        "OPD 学习动力学、Reverse KL、暴露偏差与冷启动",
        f"({ON_POLICY} AND {LANGUAGE_MODELS} AND "
        + title_or_abstract(
            "reverse KL", "mode-seeking", "learning dynamics", "student trajectories",
            "student-generated", "self-generated", "exposure bias", "compounding error",
            "distribution mismatch", "distribution shift", "off-policy",
            "warm-up", "cold start",
        )
        + ") OR "
        + title_only(
            "Learning Dynamics of On-Policy Distillation",
            "When Students Fail to Learn from Teachers",
            "On-Policy Distillation of Language Models",
            "MiniLLM",
            "Simple-OPD",
        ),
    ),
}

TITLE_NOISE_RE = re.compile(
    r"\b("
    r"jailbreak|refusal|safety|harmful|toxic|detoxif|red-team|sycophancy|persona|"
    r"bias|fairness|privacy|hallucinat|"
    r"rag|retrieval-augmented|prefix cach|prompt cach|document cach|context reuse|"
    r"kv evict|token evict|token prun|offload|pagedattention|prefill-decode|disaggregat|"
    r"edge|split computing|iot|fpga|asic|npu|spiking|cnn|vit|mobile|"
    r"closed-loop|human-in-the-loop|in-the-loop|feedback loop|loop closure|compiler|"
    r"prompt distillation|data distillation|black-box distillation|context distillation|"
    r"rlhf|grpo|ppo|dpo|rlvr|reward model|preference optimization|"
    r"medical|clinical|drug|biomedical|financial|tabular"
    r")\w*",
    re.IGNORECASE,
)

KEEP_METHOD_RE = re.compile(
    r"\b("
    r"ragged|looped|depth-recurrent|recurrent depth|mixture-of-recursions|"
    r"loopopd|loopsd|opsd|oisd|on-policy.*distill|kv replay|kv share|kv.*absence|"
    r"early exit|adaptive depth|halting|reverse kl|ouro|huginn|layerskip"
    r")\w*",
    re.IGNORECASE,
)

CORE_ANCHOR_RE = re.compile(
    r"\b("
    r"distill|reverse kl|kl divergence|kv|key-value|early exit|adaptive depth|"
    r"looped|recurrent depth|depth-recurrent|recursive|halting|ouro|huginn"
    r")\w*",
    re.IGNORECASE,
)


def wrap_query(raw_query):
    return f"({raw_query}) AND {CAT_FILTER} ANDNOT {EXCLUDE_TITLE}"


def is_noise(paper):
    title = paper["title"]
    text = f"{title} {paper['abstract']}"
    if TITLE_NOISE_RE.search(title) and not KEEP_METHOD_RE.search(title):
        return True
    if not CORE_ANCHOR_RE.search(text):
        return True
    return False


def query_url(query, per_query, sort, start=0):
    return API_URL + "?" + urlencode({
        "search_query": wrap_query(query),
        "start": start,
        "max_results": per_query,
        "sortBy": "submittedDate" if sort == "newest" else "relevance",
        "sortOrder": "descending",
    })


def fetch_feed(url):
    headers = {
        "Accept": "application/atom+xml",
        "User-Agent": "RAD-OPD-Literature-Search/1.0",
    }
    # arXiv accepts form POST requests for queries beyond its GET request-line limit.
    if len(url) + len("GET  HTTP/1.1\r\n") > ARXIV_REQUEST_LINE_LIMIT:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
        request = Request(API_URL, data=urlsplit(url).query.encode("ascii"), headers=headers)
    else:
        request = Request(url, headers=headers)
    for attempt in range(3):
        try:
            with urlopen(request, timeout=25) as response:
                return ElementTree.parse(response).getroot()
        except (URLError, TimeoutError) as error:
            delay = REQUEST_INTERVAL * 2**attempt
            if isinstance(error, HTTPError):
                if error.code not in {429, 500, 502, 503, 504}:
                    raise
                retry_after = error.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, int(retry_after))
            if attempt == 2:
                raise
            time.sleep(delay)


def parse_papers(feed):
    if feed.tag != ATOM + "feed":
        raise ValueError("arXiv 返回了非 Atom 搜索结果")
    for entry in feed.findall(ATOM + "entry"):
        path = urlsplit(entry.findtext(ATOM + "id", "")).path
        title = " ".join(entry.findtext(ATOM + "title", "").split())
        if not path.startswith("/abs/"):
            reason = " ".join(entry.findtext(ATOM + "summary", title).split())
            raise ValueError(reason)
        paper_id = re.sub(r"v\d+$", "", path.removeprefix("/abs/"))
        yield {
            "arxiv_id": paper_id,
            "title": title,
            "published": entry.findtext(ATOM + "published", "")[:10],
            "abstract": " ".join(entry.findtext(ATOM + "summary", "").split()),
            "score": 0.0,
        }


def iter_papers(query, per_query, sort, all_results):
    start = 0
    while True:
        feed = fetch_feed(query_url(query, per_query, sort, start))
        page = list(parse_papers(feed))
        yield from page
        if not all_results:
            return

        page_start = int(feed.findtext(OPENSEARCH + "startIndex", "-1"))
        total = int(feed.findtext(OPENSEARCH + "totalResults", "-1"))
        if page_start != start or total < start + len(page):
            raise ValueError(f"arXiv 返回了不一致的分页信息，起始位置 {start}")
        start += len(page)
        if start == total:
            return
        if not page:
            raise ValueError(f"arXiv 在取完 {total} 条结果前返回了空页，起始位置 {start}")
        time.sleep(REQUEST_INTERVAL)


def search(queries, per_query, sort, all_results=False):
    papers = {}
    for number, (label, query) in enumerate(queries):
        if number:
            time.sleep(REQUEST_INTERVAL)
        try:
            fetched = list(iter_papers(query, per_query, sort, all_results))
            results = [
                (rank, paper)
                for rank, paper in enumerate(fetched, 1)
                if not is_noise(paper)
            ]
        except (URLError, TimeoutError, ValueError, ElementTree.ParseError) as error:
            raise RuntimeError(f"{label} 的检索失败。{error}") from error
        print(f"{label} · 取回 {len(fetched)} 篇，保留 {len(results)} 篇", file=sys.stderr)
        seen_ids = set()
        for rank, result in results:
            paper_id = result["arxiv_id"]
            if paper_id in seen_ids:
                continue
            seen_ids.add(paper_id)
            # Reciprocal rank fusion across the selected arXiv queries.
            papers.setdefault(paper_id, result)["score"] += 1 / (60 + rank)

    sort_fields = ("published", "score") if sort == "newest" else ("score", "published")
    return sorted(papers.values(), key=lambda paper: tuple(paper[field] for field in sort_fields),
                  reverse=True)


def format_report(papers):
    blocks = [
        f'Title: {paper["title"]}\n'
        f'ArXiv ID: {paper["arxiv_id"]}\n'
        f'Date: {paper["published"]}\n'
        f'Abstract: {paper["abstract"]}'
        for paper in papers
    ]
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return number


def main():
    parser = argparse.ArgumentParser(description="检索与 RAD-OPD、Ragged KV 和循环模型早退相关的 arXiv 论文。")
    parser.add_argument("--topic", action="append", choices=TOPICS,
                        help="限定主题，可重复指定。默认搜索全部主题。")
    parser.add_argument("--query", action="append", help="自定义 arXiv 查询式，可重复指定。")
    parser.add_argument("--since", type=date.fromisoformat, help="最早提交日期，YYYY-MM-DD。")
    parser.add_argument("--until", type=date.fromisoformat, help="最晚提交日期，YYYY-MM-DD。")
    parser.add_argument("--all", dest="all_results", action="store_true",
                        help="逐页取完每个查询的结果，输出全部去重后的论文。")
    parser.add_argument("--per-query", type=positive_int, default=20,
                        help="每个查询取回的篇数。全量模式下为每页篇数。默认 20。")
    parser.add_argument("--limit", type=positive_int, default=25,
                        help="普通模式去重后最多输出的篇数。默认 25。")
    parser.add_argument("--sort", choices=("relevance", "newest"), default="relevance")
    parser.add_argument("-o", "--output", type=Path,
                        help="保存到 UTF-8 .txt 文件。未指定时写到标准输出。")
    args = parser.parse_args()
    if args.output is not None and args.output.suffix.lower() != ".txt":
        parser.error("--output 需要使用 .txt 文件名")

    selected = args.topic or (() if args.query else TOPICS)
    queries = [TOPICS[topic] for topic in dict.fromkeys(selected)]
    queries.extend((f"自定义查询 {number}", query)
                   for number, query in enumerate(args.query or (), 1))
    if args.since or args.until:
        start = args.since or date(1991, 1, 1)
        end = args.until or datetime.now(timezone.utc).date()
        if start > end:
            parser.error("--since 必须早于或等于 --until")
        date_range = f"submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]"
        queries = [(label, f"({query}) AND {date_range}") for label, query in queries]

    try:
        papers = search(queries, args.per_query, args.sort, all_results=args.all_results)
    except RuntimeError as error:
        parser.exit(1, str(error) + "\n")
    if not args.all_results:
        papers = papers[:args.limit]
    if not papers:
        print("未找到符合条件的论文。", file=sys.stderr)
    report = format_report(papers)
    if args.output is None:
        sys.stdout.write(report)
        return
    try:
        with TemporaryDirectory(dir=args.output.parent, prefix=".arxiv-report-") as directory:
            pending = Path(directory) / args.output.name
            pending.write_text(report, encoding="utf-8", newline="\n")
            pending.replace(args.output)
    except OSError as error:
        parser.exit(1, f"写入 {args.output} 失败。{error}\n")
    print(f"已保存 {len(papers)} 篇论文到 {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
