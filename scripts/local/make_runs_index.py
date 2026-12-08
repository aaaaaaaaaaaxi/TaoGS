#!/usr/bin/env python3
"""Build output/RUNS_INDEX.md: what every run under output/ actually was.

A run directory says what was produced.  It does not say with which command
line, with which tree, or on which input -- and those three are exactly what
a comparison needs.  This script recovers as much of that as the artefacts
still carry and writes it into one index, so that a comparison never has to
be reconstructed by hand from the pipeline scripts and the reflog.

Where the code version of a run comes from, in order of trust:

  1. ``run_manifest.json`` -> ``code.commit``.  The training job itself
     asked git for the commit it was running, so this is a record, not an
     inference.
  2. The pipeline log's ``git commit:`` line.  The same thing, written by
     the launcher, for the runs that do not write a manifest.
  3. The reflog timeline, matched against the job's start time.  This is an
     *inference* and is labelled as one: the tree may have carried
     uncommitted changes, or the job may have run from another worktree.

What is recovered, and from where:

  * the command line      -> the pipeline log ("fix args:") and the manifest
  * the input             -> the md5 of one prepared frame, which is enough
                             to tell two preparations apart
  * the code              -> the commit, as above
  * the result            -> PSNR and the magenta count, computed with the
                             metrics of dcfix_eval.py, over every render/gt
                             pair that exists.

Where the artefacts do not determine something, the index says so instead of
guessing: every cell is either measured or marked "unknown".

Usage:
  python scripts/local/make_runs_index.py [--output output/RUNS_INDEX.md]
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dcfix_eval import load, magenta_mask, psnr  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT = os.path.join(REPO, "output")


def git(*argv):
    try:
        return subprocess.check_output(
            ["git", *argv], cwd=REPO, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return ""


def reflog_timeline():
    """The commits that were HEAD over time, from the reflog."""
    entries = []
    for line in git("reflog", "--date=iso", "--format=%H|%gD|%gs").splitlines():
        parts = line.split("|", 2)
        if len(parts) < 3:
            continue
        sha, selector, subject = parts
        stamp = re.search(r"@\{(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", selector)
        if not stamp:
            continue
        try:
            when = datetime.strptime(stamp.group(1), "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        entries.append((when, sha, subject))
    entries.sort(key=lambda item: item[0])
    return entries


def commit_at(timeline, when):
    if when is None or not timeline:
        return None
    chosen = None
    for stamp, sha, subject in timeline:
        if stamp <= when:
            chosen = (stamp, sha, subject)
        else:
            break
    return chosen


def md5_of(path):
    try:
        digest = hashlib.md5()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def parse_log(log):
    """The facts a pipeline log states about its own run."""
    facts = {"job": None, "started": None, "source": None,
             "frames": None, "cameras": None, "fix_args": None,
             "git_commit": None, "git_dirty": None}
    if not log:
        return facts
    try:
        handle = open(log, errors="ignore")
    except OSError:
        return facts
    with handle:
        for line in handle:
            if facts["job"] is None and "job=" in line:
                match = re.search(r"job=(\d+)", line)
                stamp = re.match(r"===\s*(.+?)\s+job=", line)
                if match:
                    facts["job"] = match.group(1)
                if stamp:
                    facts["started"] = stamp.group(1)
            if facts["source"] is None and line.startswith("source="):
                facts["source"] = line.split("source=", 1)[1].split()[0]
            if facts["frames"] is None:
                match = re.search(r"frames=(\d+)\s+cameras=(\d+)", line)
                if match:
                    facts["frames"] = int(match.group(1))
                    facts["cameras"] = int(match.group(2))
            if facts["fix_args"] is None and line.startswith("fix args:"):
                facts["fix_args"] = line.split("fix args:", 1)[1].strip()
            if facts["git_commit"] is None and line.startswith("git commit:"):
                facts["git_commit"] = line.split("git commit:", 1)[1].strip()
            if facts["git_dirty"] is None and line.startswith("git dirty:"):
                facts["git_dirty"] = line.split("git dirty:", 1)[1].strip()
    return facts


def _metric_worker(pair):
    """The metrics of one render/gt pair, in a worker process."""
    render_path, gt_path = pair
    gt = load(gt_path)
    render = load(render_path)
    if gt.shape != render.shape:
        return None
    mask = gt.min(axis=2) < 250
    gt_magenta = magenta_mask(gt)
    render_magenta = magenta_mask(render)
    return (
        psnr(gt, render),
        psnr(gt, render, mask) if mask.any() else None,
        int(render_magenta.sum()),
        int((render_magenta & ~gt_magenta).sum()),
        gt.shape[0] * gt.shape[1],
        gt.shape[1],
        gt.shape[0],
    )


def collect(run_dir):
    """Everything the index knows about one run directory."""
    name = os.path.basename(run_dir.rstrip("/"))
    entry = {"name": name}
    logs = sorted(glob.glob(os.path.join(run_dir, "logs", "pipeline_*.log")))
    log = logs[0] if logs else None
    entry["log"] = log
    entry.update(parse_log(log))

    manifest_path = os.path.join(run_dir, "run", "run_manifest.json")
    manifest = None
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path) as handle:
                manifest = json.load(handle)
        except (OSError, ValueError):
            manifest = None
    entry["manifest"] = manifest is not None
    if manifest:
        budget = manifest.get("point_budget") or {}
        size = budget.get("content_size")
        if size:
            entry["canvas"] = "%dx%d" % (size[0], size[1])
        entry["manifest_code"] = manifest.get("code") or {}
        cli = manifest.get("cli_args")
        if cli:
            entry["manifest_cli"] = cli

    prepared = os.path.join(run_dir, "prepared", "image_white", "0", "00.png")
    entry["prepared_md5"] = md5_of(prepared)
    if entry["prepared_md5"] is None and os.path.isdir(os.path.join(run_dir, "prepared")):
        entry["prepared_md5"] = "复用"

    entry["render_dir"] = None
    for candidate in ("render", "render_control"):
        path = os.path.join(run_dir, candidate)
        if os.path.isdir(os.path.join(path, "render")):
            entry["render_dir"] = path
            break
    return entry


def describe_code(entry, timeline):
    """The commit a run was trained with, and how that is known."""
    code = entry.get("manifest_code") or {}
    commit = code.get("commit") or entry.get("git_commit")
    detail = []
    if commit:
        detail.append("commit `%s`" % commit[:12])
        if code.get("dirty") is True:
            detail.append("工作树有未提交改动")
        if entry.get("git_dirty") == "yes":
            detail.append("工作树有未提交改动")
        if not code.get("commit"):
            detail.append("来自流水线日志")
    when = None
    if entry.get("started"):
        for fmt in ("%a %b %d %H:%M:%S CST %Y", "%a %b %d %H:%M:%S %Y"):
            try:
                # The reflog stamps and the log stamps are both cluster local
                # time, so both stay naive.
                when = datetime.strptime(entry["started"], fmt)
                break
            except ValueError:
                continue
    inferred = commit_at(timeline, when)
    inferred_text = ("%s %s" % (inferred[1][:7], inferred[2][:40])) if inferred else "未知"
    return commit, "；".join(detail), inferred_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=os.path.join(OUTPUT, "RUNS_INDEX.md"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--no-metrics", action="store_true",
                        help="skip the PSNR/magenta computation")
    parser.add_argument("--refresh-metrics", action="store_true",
                        help="recompute the metrics even if the cache has them")
    args = parser.parse_args()

    runs = sorted(os.path.join(OUTPUT, name) for name in os.listdir(OUTPUT)
                  if os.path.isdir(os.path.join(OUTPUT, name))
                  and name not in ("logs",))
    entries = [collect(path) for path in runs]
    timeline = reflog_timeline()

    # The render metrics are the expensive part.  Every pair of every run is
    # put into one flat list so that the workers are never idle, and the
    # results are folded back into the run they belong to.  The result is
    # cached, because reading fifteen thousand 2048x1500 images takes longer
    # than everything else in this script put together.
    cache_path = os.path.splitext(args.output)[0] + "_METRICS.json"
    cached = {}
    if os.path.exists(cache_path) and not args.refresh_metrics:
        try:
            with open(cache_path) as handle:
                cached = json.load(handle)
        except (OSError, ValueError):
            cached = {}
    fresh = {}
    if not args.no_metrics:
        flat = []
        owner = []
        for entry in entries:
            if not entry.get("render_dir"):
                continue
            known = cached.get(entry["name"])
            if known and known.get("pairs"):
                continue
            for path in sorted(glob.glob(os.path.join(entry["render_dir"], "render", "*.png"))):
                name = os.path.basename(path)
                gt = os.path.join(entry["render_dir"], "gt", name)
                if os.path.exists(gt):
                    flat.append((path, gt))
                    owner.append(entry["name"])
        results = {}
        if flat:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for run_name, value in zip(owner, pool.map(_metric_worker, flat, chunksize=4)):
                    bucket = results.setdefault(run_name, {"full": [], "fg": [],
                                                           "magenta": 0, "only": 0,
                                                           "pixels": 0, "canvas": None})
                    if value is None:
                        continue
                    full, fg, mag, only, pixels, width, height = value
                    bucket["full"].append(full)
                    if fg is not None:
                        bucket["fg"].append(fg)
                    bucket["magenta"] += mag
                    bucket["only"] += only
                    bucket["pixels"] += pixels
                    bucket["canvas"] = "%dx%d" % (width, height)
        for run_name, bucket in results.items():
            if not bucket["full"]:
                continue
            fresh[run_name] = {
                "pairs": len(bucket["full"]),
                "psnr": float(np.mean(bucket["full"])),
                "psnr_fg": float(np.mean(bucket["fg"])) if bucket["fg"] else None,
                "magenta": bucket["magenta"],
                "magenta_only": bucket["only"],
                "megapixels": bucket["pixels"] / 1e6,
                "canvas": bucket["canvas"],
            }
    for entry in entries:
        metrics = fresh.get(entry["name"]) or cached.get(entry["name"])
        if metrics:
            entry["metrics"] = metrics
    if fresh:
        cached.update(fresh)
        try:
            with open(cache_path, "w") as handle:
                json.dump(cached, handle, indent=2, sort_keys=True)
        except OSError:
            pass

    lines = []
    lines.append("# output/ 运行索引")
    lines.append("")
    lines.append("本文件由 `scripts/local/make_runs_index.py` 从 output/ 下的产物自动生成，"
                 "记录每个 run 的输入、命令行、代码版本和结果指标。")
    lines.append("")
    lines.append("- **命令行**：来自流水线日志的 `fix args:` 行；没有该行的 run 用 "
                 "`run_manifest.json` 的 `cli_args`；两者都没有则记为未知。")
    lines.append("- **代码**：训练时由 `git rev-parse HEAD` 取得并写进 `run_manifest.json` 的 "
                 "`code.commit`；没有 manifest 的 run 用流水线日志的 `git commit:` 行。"
                 "两者都没有的旧 run 只能按 reflog 推断，标为「推断」。")
    lines.append("- **prepared md5**：`prepared/image_white/0/00.png` 的 md5，用来区分不同的预处理结果。")
    lines.append("- **品红**：render 中品红像素数；`仅渲染` 是减去 GT 里同样品红的部分，"
                 "即只在渲染里出现的伪影。判据 R>90 & B>90 & G<40。")
    lines.append("")

    lines.append("## 主表")
    lines.append("")
    lines.append("| run | job | 源 | 帧×相机 | 画布 | prepared md5 | 命令行 | 代码 | 前景PSNR | 品红 | 仅渲染 |")
    lines.append("|" + "|".join(["---"] * 11) + "|")
    for entry in entries:
        commit, detail, inferred = describe_code(entry, timeline)
        metrics = entry.get("metrics") or {}
        cli = entry.get("fix_args") or ("manifest: " + ", ".join(
            sorted(k for k in (entry.get("manifest_cli") or {})
                   if k.startswith(("first_frame", "dc_", "densify", "enable_", "init_"))))
            if entry.get("manifest_cli") else None)
        if commit:
            code_cell = detail or ("commit `%s`" % commit[:12])
        else:
            code_cell = "未记录；推断 %s" % inferred
        lines.append("| {name} | {job} | {src} | {fr} | {cv} | {pm} | {cli} | {code} | {fg} | {mag} | {only} |".format(
            name=entry["name"],
            job=entry.get("job") or "—",
            src=os.path.basename(entry["source"]) if entry.get("source") else "—",
            fr=("%s×%s" % (entry["frames"], entry["cameras"])) if entry.get("frames") else "—",
            cv=entry.get("canvas") or (metrics.get("canvas") if metrics else None) or "—",
            pm=(entry.get("prepared_md5") or "—")[:12],
            cli="`" + cli + "`" if cli else "—",
            code=code_cell,
            fg=("%.2f" % metrics["psnr_fg"]) if metrics.get("psnr_fg") is not None else "—",
            mag=metrics.get("magenta", "—"),
            only=metrics.get("magenta_only", "—"),
        ))
    lines.append("")

    lines.append("## reflog 时间线")
    lines.append("")
    lines.append("旧 run 的代码版本只能按这个时间线推断：run 的开始时间落在哪一行，"
                 "HEAD 就是哪一行。注意这不覆盖在别的 worktree 里跑的作业。")
    lines.append("")
    lines.append("| 时间 | HEAD | 动作 |")
    lines.append("|---|---|---|")
    for stamp, sha, subject in timeline:
        lines.append("| %s | `%s` | %s |" % (stamp.strftime("%Y-%m-%d %H:%M"), sha[:7], subject))
    lines.append("")

    lines.append("## 没有训练产物的目录")
    lines.append("")
    for entry in entries:
        if entry.get("render_dir") or entry.get("log") or entry.get("manifest"):
            continue
        contents = sorted(os.listdir(os.path.join(OUTPUT, entry["name"])))[:8]
        lines.append("- **%s**：%s" % (entry["name"], ", ".join(contents) if contents else "空"))
    lines.append("")

    with open(args.output, "w") as handle:
        handle.write("\n".join(lines))
    print("wrote %s (%d runs)" % (args.output, len(entries)))


if __name__ == "__main__":
    main()
