"""Summarise blog_e2e.jsonl: reply time per config, the stage breakdown, and cut-offs.

    python bench/blog_e2e_summary.py bench/results/2026-12-03/blog_e2e.jsonl [--max-lag 50]

All takes are reported; --max-lag adds a second table with only takes under that loop lag.
"""
import argparse
import json
import sys
from collections import defaultdict

import numpy as np


def per_turn(row):
    turns = row["turns"]
    ev = row["stt_events"]
    eos = [e[0] for e in ev if e[1] == "end_of_speech"]
    finals = [e[0] for e in ev if e[1] == "final_transcript"]
    commits = row["user_commits"]
    agent = row["agent_items"]
    tools = [t[0] for t in row["tool_calls"]]
    out = []
    for k, t in enumerate(turns):
        nxt = turns[k + 1]["start"] if k + 1 < len(turns) else 1e9
        s, e = t["start"], t["end"]
        d = {"text": t["text"], "response_ms": t["response_ms"] if t["reply_ok"] else None,
             "cutoffs": sum(s < c[0] < e for c in commits),
             "tool": any(e < w < nxt for w in tools)}
        c = next((c for c in commits if e < c[0] < nxt), None)
        if c:
            d["commit_ms"] = (c[0] - e) * 1000
            d["end_of_turn_delay"] = c[2].get("end_of_turn_delay", np.nan) * 1000
            d["transcription_delay"] = c[2].get("transcription_delay", np.nan) * 1000
            if t["first_sound"] is not None:
                d["commit_to_sound_ms"] = (t["first_sound"] - c[0]) * 1000
        x = next((x for x in eos if e < x < nxt), None)
        if x is not None:
            d["eos_ms"] = (x - e) * 1000
            f = next((f for f in finals if f >= x - 0.5 and f < nxt), None)
            if f is not None:
                d["eos_to_final_ms"] = max(0.0, (f - x) * 1000)
        a = next((a for a in agent if e < a[0] < nxt and "llm_node_ttft" in a[2]), None)
        if a:
            m = a[2]
            d["llm_node_ttft"] = m["llm_node_ttft"] * 1000
            d["tts_node_ttfb"] = m.get("tts_node_ttfb", np.nan) * 1000
            d["e2e_latency"] = m.get("e2e_latency", np.nan) * 1000
        out.append(d)
    return out


METRICS = ["response_ms", "eos_ms", "eos_to_final_ms", "commit_ms", "commit_to_sound_ms",
           "end_of_turn_delay", "transcription_delay", "llm_node_ttft", "tts_node_ttfb", "e2e_latency"]


def q(xs, p):
    return f"{np.percentile(xs, p):,.0f}" if xs else "–"


def table(rows, title):
    by = defaultdict(list)
    takes = defaultdict(int)
    for r in rows:
        by[r["config"]].extend(per_turn(r))
        takes[r["config"]] += 1
    print(f"\n## {title}\n")
    for cfg in sorted(by):
        ts = by[cfg]
        n_lines = len(ts)
        cut = sum(t["cutoffs"] for t in ts)
        noreply = sum(t["response_ms"] is None for t in ts)
        print(f"### {cfg}: {takes[cfg]} takes, {n_lines} caller lines, cut-offs {cut} "
              f"({100 * cut / max(n_lines, 1):.0f} per 100 lines), no reply {noreply}\n")
        print("| Metric (ms) | n | p50 | p90 | min | max |\n| --- | --- | --- | --- | --- | --- |")
        for m in METRICS:
            xs = [t[m] for t in ts if t.get(m) is not None and not np.isnan(t[m])]
            print(f"| {m} | {len(xs)} | {q(xs, 50)} | {q(xs, 90)} | {q(xs, 0)} | {q(xs, 100)} |")
        for label, sel in (("tool turns", True), ("non-tool turns", False)):
            xs = [t["response_ms"] for t in ts if t["tool"] == sel and t["response_ms"] is not None]
            print(f"| response_ms, {label} | {len(xs)} | {q(xs, 50)} | {q(xs, 90)} | {q(xs, 0)} | {q(xs, 100)} |")
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--max-lag", type=float, default=50.0)
    a = ap.parse_args()
    rows = [json.loads(l) for f in a.files for l in open(f, encoding="utf-8") if l.strip()]
    table(rows, "All takes")
    ok = [r for r in rows if r["max_loop_lag_ms"] <= a.max_lag]
    table(ok, f"Takes with loop lag <= {a.max_lag:.0f} ms ({len(ok)} of {len(rows)})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
