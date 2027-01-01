#!/usr/bin/env python3
"""Forward test: does the entry rule work on data the system has never seen?

    python tracker.py          # after scanner.py (scan.yml): log today's signals, settle the matured ones, summarize
    python tracker.py --demo   # synthetic data, to test the code

Every scan day (one log per closed-bar date) it records all the stocks the scanner shows, and marks the ones
that meet EVERY rule of the decision except the historical-edge requirement ("candidates"). After 10 more
sessions it replays the same trade the site describes: entry at the next open (+0.05 % slippage), the structural
stop logged that day, target 3R, exit at the close of session 10, 0.10 % round-trip cost, stop first when one bar
touches both. No trade when there was no structural stop, or the next open was within 0.2 ATR of the stop.

Edge = mean R of candidates - mean R of every logged stock of the same days (the same strong-stock pool), with a
95 % confidence interval by resampling signal days. Nothing here was fitted: the rules were fixed before the log began.

Files: research/forward/log.csv (one row per stock per signal day), research/forward/summary.json; the summary is
also written into scan/scan.json ("forward") for the site.
"""
import concurrent.futures as cf
import csv
import datetime
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dashboard as D  # noqa: E402

DIR = os.path.join(HERE, "research", "forward")
LOG = os.path.join(DIR, "log.csv")
SUMMARY = os.path.join(DIR, "summary.json")
SCAN = os.path.join(HERE, "scan", "scan.json")
COST, SLIP, HZ, TGT_R = 0.001, 0.0005, 10, 3.0
COLS = ["signal_date", "sym", "cand", "close", "stop", "atr", "code", "entry_score", "tech", "rs", "mstate", "sector",
        "logged_utc", "status", "R", "kind", "days", "ret"]


def read_log():
    if not os.path.exists(LOG):
        return []
    with open(LOG, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_log(rows):
    os.makedirs(DIR, exist_ok=True)
    with open(LOG, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLS})


def log_scan(rows, scan):
    day = scan.get("as_of")
    if not day or any(r["signal_date"] == day for r in rows):
        return 0
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")
    n = 0
    for x in scan.get("rows", []):
        f = x.get("fwd") or {}
        rows.append({"signal_date": day, "sym": x["sym"], "cand": int(bool(f.get("cand"))), "close": f.get("close") or x.get("price"),
                     "stop": f.get("stop") or "", "atr": f.get("atr") or "", "code": (x.get("decision") or {}).get("code", ""),
                     "entry_score": x.get("entry", ""), "tech": x.get("tech", ""), "rs": x.get("rs", ""), "mstate": f.get("mstate") or "",
                     "sector": x.get("sector", ""), "logged_utc": now, "status": "open"})
        n += 1
    return n


def sim(o, h, l, c, i, stop, a):
    """Same trade as backtest7_scores.sim. Returns (R, kind, days, ret) or None (no trade)."""
    e = i + 1
    if e + HZ > len(c) or stop is None:
        return None
    entry = o[e] * (1 + SLIP)
    if entry - stop < 0.2 * a:
        return None
    risk = entry - stop
    tgt = entry + TGT_R * risk
    for j in range(e, e + HZ):
        sh, th = l[j] <= stop, h[j] >= tgt
        if sh:
            px = min(o[j], stop) if j > e else stop
            ex = px * (1 - SLIP)
            return (ex - entry) / risk - COST * entry / risk, 5 if th else 2, j - e + 1, ex / entry - 1
        if th:
            ex = max(o[j], tgt) if j > e else tgt
            return (ex - entry) / risk - COST * entry / risk, 1, j - e + 1, ex / entry - 1
    ex = c[e + HZ - 1]
    return (ex - entry) / risk - COST * entry / risk, 3, HZ, ex / entry - 1


def bars(sym):
    for k in range(3):
        try:
            _, rows = D.demo_chart(sym) if D.DEMO else D.chart(sym)
            return sym, rows
        except Exception:
            time.sleep(2 * (k + 1))
    return sym, None


def settle(rows):
    """Replay every open signal old enough to have 11 sessions after it."""
    today = datetime.date.today()
    due = [r for r in rows if r["status"] == "open" and (today - datetime.date.fromisoformat(r["signal_date"])).days >= 16]
    syms = sorted({r["sym"] for r in due})
    got = {}
    with cf.ThreadPoolExecutor(max_workers=1 if D.DEMO else 4) as ex:
        for s, b in ex.map(bars, syms):
            got[s] = b
    n = 0
    for r in due:
        b = got.get(r["sym"])
        if not b:
            continue
        ny = D.DQ.NY
        dates = [datetime.datetime.fromtimestamp(x[0], ny).date().isoformat() for x in b]
        if r["signal_date"] not in dates:
            continue
        i = dates.index(r["signal_date"])
        if i + 1 + HZ > len(b):
            continue  # not enough sessions yet (holidays): try again next run
        o, h, l, c = ([float(x[k]) for x in b] for k in (1, 2, 3, 4))
        try:
            stop = float(r["stop"]) if r["stop"] not in ("", None) else None
            a = float(r["atr"]) if r["atr"] not in ("", None) else 0.0
        except ValueError:
            stop, a = None, 0.0
        res = sim(o, h, l, c, i, stop, a)
        if res is None:
            r["status"] = "no_trade"
        else:
            r.update(status="done", R=round(res[0], 4), kind=res[1], days=res[2], ret=round(res[3], 5))
        n += 1
    return n


def boot(days_c, days_a, n=2000, seed=7):
    """95 % CI of mean R(candidates) - mean R(all), resampling signal days."""
    keys = sorted(days_a)
    if len(keys) < 5:
        return None
    rnd = random.Random(seed)
    vals = []
    for _ in range(n):
        pick = [keys[rnd.randrange(len(keys))] for _ in keys]
        sc = sum(sum(days_c.get(k, [])) for k in pick)
        nc = sum(len(days_c.get(k, [])) for k in pick)
        sa = sum(sum(days_a[k]) for k in pick)
        na = sum(len(days_a[k]) for k in pick)
        if nc and na:
            vals.append(sc / nc - sa / na)
    if len(vals) < 100:
        return None
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 3), round(vals[int(0.975 * len(vals)) - 1], 3)]


def summarize(rows):
    done = [r for r in rows if r["status"] == "done"]
    cand = [r for r in done if str(r["cand"]) == "1"]
    R = lambda xs: [float(x["R"]) for x in xs]

    def stats(xs):
        v = R(xs)
        if not v:
            return {"n": 0}
        pos, neg = sum(x for x in v if x > 0), -sum(x for x in v if x < 0)
        return {"n": len(v), "exp": round(sum(v) / len(v), 3), "win": round(100 * sum(1 for x in v if x > 0) / len(v), 1),
                "pf": round(pos / neg, 2) if neg else None, "target": round(100 * sum(1 for x in xs if str(x["kind"]) == "1") / len(xs), 1)}
    days_a, days_c = {}, {}
    for r in done:
        days_a.setdefault(r["signal_date"], []).append(float(r["R"]))
        if str(r["cand"]) == "1":
            days_c.setdefault(r["signal_date"], []).append(float(r["R"]))
    sa, sc = stats(done), stats(cand)
    sg = stats([r for r in done if r.get("code") == "go"])  # what the site actually called "possible entry"
    ci = boot(days_c, days_a)
    edge = round(sc["exp"] - sa["exp"], 3) if sc.get("n") and sa.get("n") else None
    proven = bool(ci and ci[0] > 0 and sc["n"] >= 100 and len(days_c) >= 40)
    dates = sorted({r["signal_date"] for r in rows})
    return {"generated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "since": dates[0] if dates else None, "signal_days": len(dates), "logged": len(rows),
            "logged_cand": sum(1 for r in rows if str(r["cand"]) == "1"),
            "open": sum(1 for r in rows if r["status"] == "open"), "no_trade": sum(1 for r in rows if r["status"] == "no_trade"),
            "all": sa, "cand": sc, "go": sg, "logged_go": sum(1 for r in rows if r.get("code") == "go"), "cand_days": len(days_c), "edge": edge, "edge_ci": ci, "proven": proven,
            "rule": "עומדת בכל תנאי ההחלטה חוץ מהיתרון ההיסטורי",
            "trade": "כניסה בפתיחה הבאה, סטופ מבני, יעד 3R, יציאה אחרי 10 ימי מסחר, כולל עלויות",
            "proof_rule": "יתרון מוכח: רווח הסמך מעל 0, לפחות 100 עסקאות מועמדות ב-40 ימי אות לפחות"}


def main():
    D.DEMO = "--demo" in sys.argv
    D.STATIC_BUILD = True
    rows = read_log()
    scan = None
    if os.path.exists(SCAN):
        with open(SCAN, encoding="utf-8") as fh:
            scan = json.load(fh)
        print("logged %d rows for %s" % (log_scan(rows, scan), scan.get("as_of")), flush=True)
    print("settled %d signals" % settle(rows), flush=True)
    write_log(rows)
    s = summarize(rows)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        json.dump(s, fh, ensure_ascii=False, indent=1)
    if scan is not None:
        scan["forward"] = s
        with open(SCAN, "w", encoding="utf-8") as fh:
            json.dump(scan, fh, ensure_ascii=False, separators=(",", ":"), default=str)
    print(json.dumps({k: s[k] for k in ("since", "signal_days", "logged", "logged_cand", "open", "all", "cand", "edge", "edge_ci", "proven")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
