#!/usr/bin/env python3
"""Unblind Google Forms CSV responses and compute human user-study statistics.

Pure Python stdlib implementation computing:
- Author / conflict-of-interest respondent exclusion
- Win / Tie / Loss rates and non-tie win rate (`candidate` vs. `baseline`)
- Exact two-sided binomial sign-test p-value over non-ties
- Respondent-clustered 95% bootstrap confidence intervals (net preference & non-tie win%)
- Inter-rater agreement (mean majority agreement % and Fleiss' kappa)
- JSON, Markdown summary, and ready-to-paste Springer LNCS LaTeX rows
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
import re
import tempfile
from typing import Any

QID_HEADER_RE = re.compile(r"\bQ0?(\d+)\b", re.IGNORECASE)


def exact_binomial_two_sided_p(wins: int, losses: int) -> float:
    """Overflow-safe exact two-sided binomial p-value for H0: p = 0.5."""
    n = wins + losses
    if n <= 0:
        return 1.0
    k = min(wins, losses)
    log_half_n = -n * math.log(2.0)
    log_n_fact = math.lgamma(n + 1)
    tail = 0.0
    for i in range(k + 1):
        log_pmf = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_pmf)
    return min(1.0, 2.0 * tail)


def _normalize_choice(raw: str) -> str | None:
    s = raw.strip().lower()
    if not s:
        return None
    if "tie" in s or "same" in s or "equal" in s or s in ("0", "neither"):
        return "tie"
    if re.search(r"\b(?:option\s*)?a\b|\brow\s*a\b", s) or s == "a":
        return "A"
    if re.search(r"\b(?:option\s*)?b\b|\brow\s*b\b", s) or s == "b":
        return "B"
    return None


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _fleiss_kappa(item_counts: list[tuple[int, int, int]]) -> float | None:
    """Compute Fleiss' kappa across 3 categories (candidate_win, tie, baseline_win)."""
    valid = [c for c in item_counts if sum(c) >= 2]
    if not valid:
        return None
    n_raters_set = {sum(c) for c in valid}
    if len(n_raters_set) != 1:
        # Fallback to generalized average N_i when item counts differ slightly
        n_total = sum(sum(c) for c in valid)
        p_j = [sum(c[j] for c in valid) / n_total for j in range(3)]
        p_e = sum(p * p for p in p_j)
        p_i_list = [sum(c[j] * (c[j] - 1) for j in range(3)) / (sum(c) * (sum(c) - 1)) for c in valid]
    else:
        n_raters = next(iter(n_raters_set))
        n_items = len(valid)
        p_j = [sum(c[j] for c in valid) / (n_items * n_raters) for j in range(3)]
        p_e = sum(p * p for p in p_j)
        p_i_list = [(sum(c[j] * c[j] for j in range(3)) - n_raters) / (n_raters * (n_raters - 1)) for c in valid]
    p_bar = sum(p_i_list) / len(p_i_list)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return (p_bar - p_e) / (1.0 - p_e)


def _summarize_subset(
    *,
    name: str,
    qids: list[str],
    respondent_outcomes: list[dict[str, str]],
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    wins = 0
    ties = 0
    losses = 0
    item_counts: list[tuple[int, int, int]] = []
    maj_rates: list[float] = []

    for qid in qids:
        w_q = 0
        t_q = 0
        l_q = 0
        for r_map in respondent_outcomes:
            out = r_map.get(qid)
            if out == "candidate_win":
                w_q += 1
            elif out == "tie":
                t_q += 1
            elif out == "baseline_win":
                l_q += 1
        wins += w_q
        ties += t_q
        losses += l_q
        tot_q = w_q + t_q + l_q
        if tot_q > 0:
            item_counts.append((w_q, t_q, l_q))
            maj_rates.append(max(w_q, t_q, l_q) / tot_q)

    total = wins + ties + losses
    non_ties = wins + losses
    net_pref = (wins - losses) / total if total else 0.0
    non_tie_win = wins / non_ties if non_ties else 0.0

    # Respondent-clustered bootstrap 95% CIs
    rng = random.Random(seed)
    n_resp = len(respondent_outcomes)
    boot_net: list[float] = []
    boot_nontie: list[float] = []
    if n_resp > 0 and total > 0:
        # Precompute per-respondent tuples (w, t, l) on `qids` for fast resampling
        resp_triples: list[tuple[int, int, int]] = []
        for r_map in respondent_outcomes:
            rw = sum(1 for q in qids if r_map.get(q) == "candidate_win")
            rt = sum(1 for q in qids if r_map.get(q) == "tie")
            rl = sum(1 for q in qids if r_map.get(q) == "baseline_win")
            resp_triples.append((rw, rt, rl))

        for _ in range(n_bootstrap):
            bw = bt = bl = 0
            for _j in range(n_resp):
                rw, rt, rl = resp_triples[rng.randrange(n_resp)]
                bw += rw
                bt += rt
                bl += rl
            btot = bw + bt + bl
            bnt = bw + bl
            if btot > 0:
                boot_net.append((bw - bl) / btot)
            if bnt > 0:
                boot_nontie.append(bw / bnt)

    boot_net.sort()
    boot_nontie.sort()
    kappa = _fleiss_kappa(item_counts)

    return {
        "name": name,
        "n_items": len(qids),
        "n_respondents": n_resp,
        "n_judgments": total,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_pct": round(100.0 * wins / total, 2) if total else 0.0,
        "tie_pct": round(100.0 * ties / total, 2) if total else 0.0,
        "loss_pct": round(100.0 * losses / total, 2) if total else 0.0,
        "non_tie_win_pct": round(100.0 * non_tie_win, 2),
        "non_tie_win_ci95_pct": [
            round(100.0 * _quantile(boot_nontie, 0.025), 2),
            round(100.0 * _quantile(boot_nontie, 0.975), 2),
        ],
        "net_pref": round(net_pref, 4),
        "net_pref_ci95": [
            round(_quantile(boot_net, 0.025), 4),
            round(_quantile(boot_net, 0.975), 4),
        ],
        "sign_test_p_two_sided": exact_binomial_two_sided_p(wins, losses),
        "mean_majority_agreement_pct": round(100.0 * (sum(maj_rates) / len(maj_rates)), 2) if maj_rates else 0.0,
        "fleiss_kappa": round(kappa, 4) if kappa is not None else None,
    }


def analyze_user_study(
    *,
    responses_csv: Path,
    blind_key_csv: Path,
    output_dir: Path,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    key_rows: dict[str, dict[str, str]] = {}
    with blind_key_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key_rows[row["qid"].strip().upper()] = row
    if not key_rows:
        raise ValueError(f"Empty blind key CSV: {blind_key_csv}")

    with responses_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        raw_rows = list(reader)

    col_to_qid: dict[str, str] = {}
    author_col: str | None = None
    for hdr in headers:
        low = hdr.lower()
        if any(tok in low for tok in ("author", "team", "conflict", "aware")):
            author_col = hdr
            continue
        m = QID_HEADER_RE.search(hdr)
        if m:
            qid = f"Q{int(m.group(1)):02d}"
            if qid in key_rows:
                col_to_qid[hdr] = qid

    if len(col_to_qid) != len(key_rows):
        missing = sorted(set(key_rows) - set(col_to_qid.values()))
        raise ValueError(f"Could not match all question columns in CSV headers. Missing: {missing}")

    excluded_authors = 0
    respondent_outcomes: list[dict[str, str]] = []
    for row in raw_rows:
        if author_col is not None and (row.get(author_col) or "").strip().lower().startswith("y"):
            excluded_authors += 1
            continue
        r_out: dict[str, str] = {}
        for col, qid in col_to_qid.items():
            choice = _normalize_choice(row.get(col) or "")
            if choice is None:
                continue
            krow = key_rows[qid]
            if choice == "tie":
                r_out[qid] = "tie"
            else:
                chosen_method = krow["method_a"] if choice == "A" else krow["method_b"]
                if chosen_method == krow["canonical_candidate"]:
                    r_out[qid] = "candidate_win"
                elif chosen_method == krow["canonical_baseline"]:
                    r_out[qid] = "baseline_win"
                else:
                    raise ValueError(f"Unexpected method {chosen_method!r} for {qid}")
        if r_out:
            respondent_outcomes.append(r_out)

    ordered_groups = []
    for qid in sorted(key_rows):
        grp = key_rows[qid]["comparison_group"]
        if grp not in ordered_groups:
            ordered_groups.append(grp)

    group_summaries = [
        _summarize_subset(
            name=grp,
            qids=[q for q in sorted(key_rows) if key_rows[q]["comparison_group"] == grp],
            respondent_outcomes=respondent_outcomes,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        for grp in ordered_groups
    ]
    part_summaries = [
        _summarize_subset(
            name=f"Part ({part})",
            qids=[q for q in sorted(key_rows) if key_rows[q]["part"] == part],
            respondent_outcomes=respondent_outcomes,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        for part in ("legibility", "stability")
        if any(key_rows[q]["part"] == part for q in key_rows)
    ]

    summary = {
        "n_raw_rows": len(raw_rows),
        "excluded_authors": excluded_authors,
        "n_external_respondents": len(respondent_outcomes),
        "n_bootstrap": n_bootstrap,
        "groups": group_summaries,
        "parts": part_summaries,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "user_study_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Blind Human User Study Summary",
        "",
        f"- **External Respondents:** `{len(respondent_outcomes)}` (excluded `{excluded_authors}` author/conflict rows out of `{len(raw_rows)}`)",
        f"- **Bootstrap Resamples:** `{n_bootstrap}` (respondent-clustered 95% CI)",
        "",
        "| Comparison Group | Items | Judgments | LoRA Win% | Tie% | Baseline Win% | Non-Tie Win% [95% CI] | Sign-Test $p$ | Majority Agree% | Fleiss $\\kappa$ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in group_summaries + part_summaries:
        ci_l, ci_h = g["non_tie_win_ci95_pct"]
        kap = f"{g['fleiss_kappa']:.3f}" if g["fleiss_kappa"] is not None else "---"
        md_lines.append(
            f"| `{g['name']}` | {g['n_items']} | {g['n_judgments']} | {g['win_pct']:.1f}% | {g['tie_pct']:.1f}% | {g['loss_pct']:.1f}% | "
            f"{g['non_tie_win_pct']:.1f}% [{ci_l:.1f}, {ci_h:.1f}] | {g['sign_test_p_two_sided']:.4g} | {g['mean_majority_agreement_pct']:.1f}% | {kap} |"
        )

    md_lines.extend(
        [
            "",
            "## LaTeX Snippet (`main.tex`)",
            "```latex",
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "Comparison & Items$\\times$Raters & LoRA Win / Tie / Loss (\\%) & Non-Tie Win [95\\% CI] & Sign $p$ & Agree (\\%) \\\\",
            "\\midrule",
        ]
    )
    for g in group_summaries:
        ci_l, ci_h = g["non_tie_win_ci95_pct"]
        p_val = g["sign_test_p_two_sided"]
        p_str = "$<10^{-4}$" if p_val < 1e-4 else f"{p_val:.4f}"
        md_lines.append(
            f"\\texttt{{{g['name']}}} & {g['n_items']}$\\times${g['n_respondents']} & "
            f"{g['win_pct']:.1f} / {g['tie_pct']:.1f} / {g['loss_pct']:.1f} & "
            f"{g['non_tie_win_pct']:.1f}\\% [{ci_l:.1f}, {ci_h:.1f}] & {p_str} & {g['mean_majority_agreement_pct']:.1f}\\% \\\\"
        )
    md_lines.extend(["\\bottomrule", "\\end{tabular}", "```", ""])
    (output_dir / "user_study_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary


def run_dry_run() -> int:
    with tempfile.TemporaryDirectory(prefix="sc203-analyze-us-dry-") as td:
        tmp = Path(td)
        key_csv = tmp / "blind_key.csv"
        resp_csv = tmp / "responses.csv"
        q_rows = [
            ("Q01", "legibility", "realce_val", "legibility: lora3_s0p75 vs base_dossr", "base_dossr", "lora3_s0p75", "base_dossr", "lora3_s0p75", "0"),
            ("Q02", "legibility", "realsrval", "legibility: lora3_s0p75 vs ccsr_v2", "ccsr_v2", "lora3_s0p75", "lora3_s0p75", "ccsr_v2", "1"),
            ("Q11", "stability", "realsrval", "stability: lora3_s1p00 vs ccsr_v2", "ccsr_v2", "lora3_s1p00", "lora3_s1p00", "ccsr_v2", "1"),
        ]
        with key_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["qid", "part", "suite", "comparison_group", "canonical_baseline", "canonical_candidate", "method_a", "method_b", "flipped"])
            writer.writerows(q_rows)

        with resp_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Timestamp", "Are you an author?", "Q01 Legibility", "Q02 Legibility", "Q11 Stability"])
            # 1 author (excluded) + 6 external raters favoring LoRA 3
            writer.writerow(["t0", "Yes", "Option B", "Option A", "Row A"])
            for i in range(6):
                writer.writerow([f"t{i+1}", "No", "Option B", "About the same (Tie)" if i == 0 else "Option A", "Row A"])

        out_dir = tmp / "out"
        res = analyze_user_study(responses_csv=resp_csv, blind_key_csv=key_csv, output_dir=out_dir, n_bootstrap=200)
        assert res["excluded_authors"] == 1
        assert res["n_external_respondents"] == 6
        assert (out_dir / "user_study_summary.json").is_file()
        assert (out_dir / "user_study_summary.md").is_file()
    print("[PASS] analyze_blind_user_study.py --dry-run (author filtering, unblinding, sign test, bootstrap CIs, kappa)")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses-csv", type=Path, default=None)
    parser.add_argument("--blind-key", type=Path, default=Path("results/user_study/blind_key.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/user_study"))
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        return run_dry_run()
    if args.responses_csv is None:
        raise ValueError("--responses-csv is required unless --dry-run is set")
    res = analyze_user_study(
        responses_csv=args.responses_csv.expanduser(),
        blind_key_csv=args.blind_key.expanduser(),
        output_dir=args.output_dir.expanduser(),
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
