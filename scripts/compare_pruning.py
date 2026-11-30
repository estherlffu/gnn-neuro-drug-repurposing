#!/usr/bin/env python3
"""Pruning comparison table: seed set x k → JSON + LaTeX.

Generates the paper-style table with absolute node/edge counts and
retention percentages. The experimental setting (BPO+GEN+DIS, k=1) is
bolded in the LaTeX output.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gnn_neuro.data.load_optimuskg import load_optimuskg
from gnn_neuro.data.prune import _expand_disease_descendants, _genes_from_bpo, prune_subgraph
from gnn_neuro.data.seeds import load_seed_config, resolve_seed_ids


def latex_escape(s: str) -> str:
    return s.replace("_", "\\_")


def rows_to_latex(
    rows: list[dict],
    *,
    n_nodes_full: int,
    n_edges_full: int,
    bold_seeds: str = "BPO+GEN+DIS",
    bold_k: int = 1,
) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Pruning statistics for each seed set and hop radius $k$. "
        r"Nodes and edges are counts retained from OptimusKG; "
        r"``Nodes/Edges retained'' are percentages of the full graph; "
        r"time is wall-clock for one prune call. "
        r"The setting used in our experiments (BPO+GEN+DIS, $k{=}1$) is in bold.}",
        r"\label{tab:prune-stats}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Seeds & $k$ & Nodes & Nodes retained & Edges & Edges retained & Time (s) \\",
        r"\midrule",
    ]

    prev_seeds = None
    for i, row in enumerate(rows):
        seeds = row["seeds"]
        k = int(row["k"])
        bold = seeds == bold_seeds and k == bold_k
        seed_cell = seeds if seeds != prev_seeds else ""
        prev_seeds = seeds

        def fmt(x: str) -> str:
            return rf"\textbf{{{x}}}" if bold else x

        nodes = f"{row['nodes']:,}"
        nodes_pct = f"{row['nodes_pct']:.2f}\\%"
        edges = f"{row['edges']:,}"
        edges_pct = f"{row['edges_pct']:.2f}\\%"
        secs = f"{row.get('time_sec', float('nan')):.2f}"
        lines.append(
            f"{fmt(latex_escape(seed_cell))} & {fmt(str(k))} & "
            f"{fmt(nodes)} & {fmt(nodes_pct)} & {fmt(edges)} & {fmt(edges_pct)} & "
            f"{fmt(secs)} \\\\"
        )
        # Light separator between seed groups
        next_seeds = rows[i + 1]["seeds"] if i + 1 < len(rows) else None
        if next_seeds is not None and next_seeds != seeds:
            lines.append(r"\midrule")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
            f"% full graph: nodes={n_nodes_full:,} edges={n_edges_full:,}",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", default="outputs/pruning_comparison.json")
    parser.add_argument("--latex-out", default="outputs/pruning_comparison_table.tex")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    seed_cfg = load_seed_config(ROOT / cfg["seeds_config"])
    seeds = resolve_seed_ids(seed_cfg, ROOT)
    prune_cfg = seed_cfg.get("prune", {})
    type_allow = prune_cfg.get(
        "type_allow",
        ["GEN", "DRG", "DIS", "BPO", "PWY"],
    )

    print("Loading graph...")
    nodes, edges = load_optimuskg(
        lcc=cfg["kg"].get("lcc", True),
        nodes_path=cfg["kg"].get("nodes_path"),
        edges_path=cfg["kg"].get("edges_path"),
    )
    n_nodes = nodes.height
    n_edges = edges.height

    diseases = _expand_disease_descendants(edges, set(seeds["diseases"]))
    diseases &= set(nodes["id"].to_list())
    genes = set(seeds["gene"]) | _genes_from_bpo(edges, seeds["bpo"])
    genes &= set(nodes["id"].to_list())
    bpo = seeds["bpo"] & set(nodes["id"].to_list())

    print(f"Full graph: nodes={n_nodes:,} edges={n_edges:,}")
    print(f"type_allow={type_allow}")
    print(f"seeds: BPO={len(bpo)}, gene={len(genes)}, disease={len(diseases)}")

    settings = [
        ("BPO+GEN", False, [1, 2]),
        ("BPO+GEN+DIS", True, [1, 2, 3]),
    ]

    rows: list[dict] = []
    print()
    print(
        "Asymptotic note: with |V|,|E| the full graph and E_allow the "
        "type-filtered edges, one prune is "
        "O(|E| + k·|E_allow|) time (plus seed expansion); larger seed "
        "sets grow the k-hop frontier faster in practice."
    )
    print()
    header = (
        f"{'Seeds':<16}{'k':>3}"
        f"{'Nodes':>10}{'Nodes%':>10}"
        f"{'Edges':>12}{'Edges%':>10}"
        f"{'Time(s)':>10}"
    )
    print(header)
    print("-" * len(header))

    for name, use_disease, ks in settings:
        for k in ks:
            t0 = time.perf_counter()
            _pn, _pe, stats = prune_subgraph(
                nodes,
                edges,
                bpo_ids=bpo,
                disease_ids=diseases if use_disease else set(),
                gene_ids=genes,
                k=k,
                type_allow=type_allow,
                expand_disease_descendants=False,  # already expanded above
            )
            elapsed = time.perf_counter() - t0
            row = {
                "seeds": name,
                "k": k,
                "nodes": int(stats["n_nodes"]),
                "nodes_pct": 100.0 * stats["n_nodes"] / n_nodes,
                "edges": int(stats["n_edges"]),
                "edges_pct": 100.0 * stats["n_edges"] / n_edges,
                "indication_kept": int(stats["n_indication"]),
                "n_core": int(stats["n_core"]),
                "n_drugs": int(stats["n_drugs"]),
                "time_sec": float(elapsed),
            }
            rows.append(row)
            mark = " *" if name == "BPO+GEN+DIS" and k == 1 else ""
            print(
                f"{name:<16}{k:>3}"
                f"{row['nodes']:>10,}"
                f"{row['nodes_pct']:>9.2f}%"
                f"{row['edges']:>12,}"
                f"{row['edges_pct']:>9.2f}%"
                f"{row['time_sec']:>10.2f}"
                f"{mark}"
            )

    out = {
        "n_nodes_full": n_nodes,
        "n_edges_full": n_edges,
        "type_allow": type_allow,
        "complexity": {
            "time": "O(|E| + k * |E_allow|) plus seed expansion",
            "space": "O(|V| + |E_allow|) for traversal structures",
            "note": (
                "Seed-set size does not change the worst-case bound but "
                "increases frontier growth / retained |V'|,|E'| at fixed k."
            ),
        },
        "rows": rows,
        "recommended": next(r for r in rows if r["seeds"] == "BPO+GEN+DIS" and r["k"] == 1),
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))

    latex = rows_to_latex(rows, n_nodes_full=n_nodes, n_edges_full=n_edges)
    latex_path = ROOT / args.latex_out
    latex_path.write_text(latex)

    print()
    print(f"Wrote {out_path}")
    print(f"Wrote {latex_path}")
    print("Paste the .tex into Overleaf (booktabs + table* already assumed).")


if __name__ == "__main__":
    main()
