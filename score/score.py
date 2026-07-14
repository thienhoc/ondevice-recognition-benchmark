#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Wi Studio Open Lab On-device Recognition Benchmark — Scorer (offline, stdlib-only)

Chấm điểm output nhận diện sản phẩm so với ground truth do người nhập, rồi in báo cáo
confidence, hallucination và latency cho single-photo/multi-photo runs.

KHÔNG gọi mạng, KHÔNG SDK ngoài — chỉ Python 3 stdlib. Phần đo on-device chạy trên
iPhone thật bằng `measure/OnDeviceRecognizer.swift`, xuất ra predictions.json; script này
chỉ chấm điểm offline.

Chạy:
    python3 score.py <predictions.json> <ground_truth.csv> [--gates gates.json] [--out summary.json]

Demo (dữ liệu tổng hợp đi kèm — chứng minh script chạy đúng):
    python3 score.py sample_predictions.json sample_ground_truth.csv
"""
import argparse
import csv
import json
import math
import re
import sys
import unicodedata

# Field text được chấm bằng so khớp mềm
TEXT_FIELDS = ["brand", "product_name", "variant", "category", "size", "purpose"]

# Gate mặc định chỉ là một baseline có thể thay bằng --gates. Harness tính số đo;
# nhóm triển khai phải chốt ngưỡng cuối bằng dữ liệu phù hợp với miền của họ.
DEFAULT_GATES = {
    "min_usable_rate": 0.80,
    "min_acceptance": {"brand": 0.85, "product_name": 0.85, "category": 0.85},
    "max_hallucination_rate": 0.02,   # unsupported expiry/PAO values are treated as unsafe
    "max_latency_p90_ms": 8000,       # phần AI on-device; capture→review tổng < 12s (Spike §6)
    "soft_match_jaccard": 0.60,
}


def norm(x):
    """Chuẩn hoá: lowercase, bỏ dấu tiếng Việt, bỏ dấu câu, gộp khoảng trắng."""
    if x is None:
        return ""
    s = str(x).strip().lower()
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_null(v):
    return v is None or str(v).strip() == ""


def soft_eq(pred, gold, jaccard_threshold):
    """So khớp mềm cho field text: bằng sau chuẩn hoá, hoặc substring, hoặc token Jaccard >= ngưỡng."""
    np_, ng = norm(pred), norm(gold)
    if np_ == "" or ng == "":
        return False
    if np_ == ng:
        return True
    if np_ in ng or ng in np_:
        return True
    ta, tb = set(np_.split()), set(ng.split())
    if ta and tb:
        inter, union = len(ta & tb), len(ta | tb)
        if union and inter / union >= jaccard_threshold:
            return True
    return False


def num_eq(pred, gold):
    try:
        return abs(float(pred) - float(gold)) < 1e-9
    except (TypeError, ValueError):
        return False


def percentile(values, p):
    """Phân vị theo nội suy tuyến tính (giống numpy mặc định)."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return s[f] * (c - k) + s[c] * (k - f)


def truthy(v):
    return str(v).strip().lower() in ("yes", "y", "true", "1", "co", "có")


def load_ground_truth(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {row["image_id"]: row for row in csv.DictReader(f)}


def load_predictions(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("predictions.json phải là một JSON array")
    return data


def score(predictions, gt, gates):
    jac = gates.get("soft_match_jaccard", 0.60)
    n = len(predictions)
    usable = 0
    acc_correct = {k: 0 for k in TEXT_FIELDS + ["printed_expiry", "pao_months"]}
    acc_total = {k: 0 for k in TEXT_FIELDS + ["printed_expiry", "pao_months"]}
    # null-correctness / hallucination cho HSD + PAO
    null = {"printed_expiry": {"halluc": 0, "correct": 0, "total": 0},
            "pao_months": {"halluc": 0, "correct": 0, "total": 0}}
    latency = {"single": [], "multi": []}
    missing_gt = []

    for p in predictions:
        iid = p.get("image_id")
        fields = p.get("field" if "field" in p else "fields", {}) or {}
        mode = (p.get("photo_mode") or "single").lower()
        err = p.get("error")
        g = gt.get(iid)
        if g is None:
            missing_gt.append(iid)
            continue

        # latency (loại ca lỗi/không có số)
        lm = p.get("latency_ms")
        if not err and isinstance(lm, (int, float)) and lm > 0:
            latency.setdefault(mode, []).append(lm)

        # usable = không lỗi và có brand hoặc product_name
        if not err and (not is_null(fields.get("brand")) or not is_null(fields.get("product_name"))):
            usable += 1

        # text fields: chỉ chấm khi GT có giá trị
        for k in TEXT_FIELDS:
            gv = g.get(k)
            if not is_null(gv):
                acc_total[k] += 1
                if soft_eq(fields.get(k), gv, jac):
                    acc_correct[k] += 1

        # HSD: phân biệt nhìn-thấy (chấm acceptance) vs không-thấy (chấm null/hallucination)
        _score_visibility_field(g, fields, "printed_expiry", "expiry_visible",
                                acc_total, acc_correct, null, compare=lambda a, b: norm(a) == norm(b))
        # PAO: số tháng
        _score_visibility_field(g, fields, "pao_months", "pao_visible",
                                acc_total, acc_correct, null, compare=num_eq)

    def rate(c, t):
        return (c / t) if t else None

    return {
        "n_predictions": n,
        "n_scored": n - len(missing_gt),
        "missing_ground_truth": missing_gt,
        "usable_rate": rate(usable, n - len(missing_gt)),
        "acceptance": {k: rate(acc_correct[k], acc_total[k]) for k in acc_total},
        "acceptance_counts": {k: [acc_correct[k], acc_total[k]] for k in acc_total},
        "expiry_null": null["printed_expiry"],
        "pao_null": null["pao_months"],
        "hallucination_rate_expiry": rate(null["printed_expiry"]["halluc"], null["printed_expiry"]["total"]),
        "hallucination_rate_pao": rate(null["pao_months"]["halluc"], null["pao_months"]["total"]),
        "latency": {
            "single": _lat_summary(latency.get("single", [])),
            "multi": _lat_summary(latency.get("multi", [])),
        },
    }


def _score_visibility_field(g, fields, field, visible_col, acc_total, acc_correct, null, compare):
    pv = fields.get(field)
    if truthy(g.get(visible_col, "")):
        # nhìn thấy → phải đọc đúng
        if not is_null(g.get(field)):
            acc_total[field] += 1
            if not is_null(pv) and compare(pv, g.get(field)):
                acc_correct[field] += 1
    else:
        # không nhìn thấy → phải trả null, không được bịa
        null[field]["total"] += 1
        if is_null(pv):
            null[field]["correct"] += 1
        else:
            null[field]["halluc"] += 1


def _lat_summary(vals):
    if not vals:
        return {"n": 0, "p50_ms": None, "p90_ms": None}
    return {"n": len(vals), "p50_ms": round(percentile(vals, 50), 1),
            "p90_ms": round(percentile(vals, 90), 1)}


def evaluate_gate(r, gates):
    checks = []

    def chk(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    ur = r["usable_rate"]
    chk("usable_rate", ur is not None and ur >= gates["min_usable_rate"],
        f"{_pct(ur)} >= {_pct(gates['min_usable_rate'])}")
    for k, thr in gates["min_acceptance"].items():
        a = r["acceptance"].get(k)
        chk(f"acceptance.{k}", a is not None and a >= thr, f"{_pct(a)} >= {_pct(thr)}")
    he = r["hallucination_rate_expiry"]
    chk("hallucination.expiry", he is not None and he <= gates["max_hallucination_rate"],
        f"{_pct(he)} <= {_pct(gates['max_hallucination_rate'])}")
    hp = r["hallucination_rate_pao"]
    chk("hallucination.pao", hp is not None and hp <= gates["max_hallucination_rate"],
        f"{_pct(hp)} <= {_pct(gates['max_hallucination_rate'])}")
    for mode in ("single", "multi"):
        p90 = r["latency"][mode]["p90_ms"]
        if p90 is not None:
            chk(f"latency.{mode}.p90", p90 <= gates["max_latency_p90_ms"],
                f"{p90:.0f}ms <= {gates['max_latency_p90_ms']}ms")
    passed = all(c["pass"] for c in checks)
    return passed, checks


def _pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def render(r, passed, checks, gates):
    L = []
    L.append("=" * 64)
    L.append("Wi Studio Open Lab On-device Recognition Benchmark — Report")
    L.append("=" * 64)
    L.append(f"Predictions: {r['n_predictions']}  |  Chấm được: {r['n_scored']}"
             + (f"  |  Thiếu GT: {len(r['missing_ground_truth'])}" if r['missing_ground_truth'] else ""))
    L.append("")
    L.append(f"Usable rate          : {_pct(r['usable_rate'])}")
    L.append("Field acceptance (sau soft-match, trước khi user sửa):")
    for k in TEXT_FIELDS + ["printed_expiry", "pao_months"]:
        c, t = r["acceptance_counts"][k]
        L.append(f"  - {k:<16}: {_pct(r['acceptance'][k])}  ({c}/{t})")
    L.append("")
    L.append("Trust guardrail — do not invent values that are not visible:")
    L.append(f"  - HSD hallucination  : {_pct(r['hallucination_rate_expiry'])}"
             f"  (bịa {r['expiry_null']['halluc']}/{r['expiry_null']['total']} ca không-thấy)")
    L.append(f"  - PAO hallucination  : {_pct(r['hallucination_rate_pao'])}"
             f"  (bịa {r['pao_null']['halluc']}/{r['pao_null']['total']} ca không-thấy)")
    L.append("")
    L.append("Latency — compare single vs multi-photo:")
    for mode in ("single", "multi"):
        s = r["latency"][mode]
        if s["n"]:
            L.append(f"  - {mode:<6}: n={s['n']}  p50={s['p50_ms']:.0f}ms  p90={s['p90_ms']:.0f}ms")
        else:
            L.append(f"  - {mode:<6}: (không có mẫu)")
    L.append("")
    L.append("-" * 64)
    L.append("GATE (baseline thresholds; replace with domain evidence):")
    for c in checks:
        L.append(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['check']:<22} {c['detail']}")
    L.append("-" * 64)
    L.append(f"==> GATE TỔNG: {'PASS' if passed else 'FAIL'}")
    if not passed:
        L.append("    (FAIL = chưa đạt ngưỡng đề xuất; sửa prompt/capture/schema rồi đo lại — Spike §6)")
    L.append("=" * 64)
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="Wi Studio Open Lab recognition benchmark scorer (stdlib-only)")
    ap.add_argument("predictions", help="predictions.json (mảng output từ OnDeviceRecognizer)")
    ap.add_argument("ground_truth", help="ground_truth.csv (do người nhập)")
    ap.add_argument("--gates", help="gates.json override (mặc định = Spike §6)", default=None)
    ap.add_argument("--out", help="ghi summary JSON ra file", default=None)
    args = ap.parse_args()

    gates = dict(DEFAULT_GATES)
    if args.gates:
        with open(args.gates, encoding="utf-8") as f:
            gates.update(json.load(f))

    gt = load_ground_truth(args.ground_truth)
    preds = load_predictions(args.predictions)
    r = score(preds, gt, gates)
    passed, checks = evaluate_gate(r, gates)

    print(render(r, passed, checks, gates))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"summary": r, "gate_pass": passed, "checks": checks, "gates": gates},
                      f, ensure_ascii=False, indent=2)
        print(f"\n[summary JSON -> {args.out}]")

    # Exit 0 nếu script chạy xong (kể cả GATE FAIL). Nonzero chỉ khi lỗi runtime.
    return 0


if __name__ == "__main__":
    sys.exit(main())
