#!/usr/bin/env python3
"""Build a size-matched random prune that reuses the shared clinical split.

Ablation: same ~node count as biological BPO+GEN+DIS k=1 prune, but nodes
chosen randomly (plus must-keep clinical endpoints). Compares biology vs size.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gnn_neuro.data.load_optimuskg import load_optimuskg, summarize_graph
from gnn_neuro.data.prune import prune_subgraph, random_size_matched_subgraph
from gnn_neuro.data.seeds import load_seed_config, resolve_seed_ids
from gnn_neuro.data.splits import apply_clinical_split
from gnn_neuro.data.tensorize import build_kg_index


def _write_graph(
    out: Path,
    *,
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    split,
    stats: dict,
    clinical_relations: tuple[str, ...],
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    kg = build_kg_index(
        nodes,
        split.graph_edges,
        {"train": split.train, "val": split.val, "test": split.test},
        clinical_relations=clinical_relations,
    )
    nodes.write_parquet(out / "nodes.parquet")
    edges.write_parquet(out / "edges.parquet")
    split.graph_edges.write_parquet(out / "graph_edges.parquet")
    split.train.write_parquet(out / "split_train.parquet")
    split.val.write_parquet(out / "split_val.parquet")
    split.test.write_parquet(out / "split_test.parquet")
    torch.save(
        {
            "entity2id": kg.entity2id,
            "id2entity": kg.id2entity,
            "relation2id": kg.relation2id,
            "id2relation": kg.id2relation,
            "node_labels": kg.node_labels,
            "drug_ids": kg.drug_ids,
            "disease_ids": kg.disease_ids,
            "triples": kg.triples,
            "clinical": kg.clinical,
            "stats": stats,
        },
        out / "kg_index.pt",
    )
    (out / "stats.json").write_text(json.dumps({"stats": stats, "split": {
        "train": split.train.height, "val": split.val.height, "test": split.test.height,
    }}, indent=2))
    print(
        f"Wrote {out} | nodes={nodes.height} edges={edges.height} "
        f"split={split.train.height}/{split.val.height}/{split.test.height}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", default="outputs/graph_random_matched")
    parser.add_argument("--shared-split-dir", default="outputs/shared_split")
    parser.add_argument("--n-nodes-target", type=int, default=0,
                        help="0 = match biological prune node count")
    parser.add_argument("--rng-seed", type=int, default=42)
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    seed_cfg = load_seed_config(ROOT / cfg["seeds_config"])
    seeds = resolve_seed_ids(seed_cfg, ROOT)
    split_cfg = cfg["split"]
    clinical_relations = tuple(split_cfg.get("relations", ["INDICATION", "CONTRAINDICATION"]))
    prune_cfg = seed_cfg.get("prune", {})

    split_dir = ROOT / args.shared_split_dir
    train = pl.read_parquet(split_dir / "split_train.parquet")
    val = pl.read_parquet(split_dir / "split_val.parquet")
    test = pl.read_parquet(split_dir / "split_test.parquet")
    print(f"Loaded shared split: train={train.height} val={val.height} test={test.height}")

    print("Loading OptimusKG...")
    full_nodes, full_edges = load_optimuskg(
        lcc=cfg["kg"].get("lcc", True),
        nodes_path=cfg["kg"].get("nodes_path"),
        edges_path=cfg["kg"].get("edges_path"),
    )
    print("Full graph:", summarize_graph(full_nodes, full_edges))

    # Biological prune size target (same setting as main experiments).
    if args.n_nodes_target <= 0:
        _bn, _be, bio_stats = prune_subgraph(
            full_nodes,
            full_edges,
            bpo_ids=seeds["bpo"],
            disease_ids=seeds["diseases"],
            gene_ids=seeds["gene"],
            k=int(prune_cfg.get("k", 1)),
            type_allow=prune_cfg.get("type_allow"),
            expand_disease_descendants=True,
        )
        n_target = int(bio_stats["n_nodes"])
        print(f"Biological prune target nodes={n_target} edges={bio_stats['n_edges']}")
    else:
        n_target = args.n_nodes_target
        print(f"Using explicit n_nodes_target={n_target}")

    # Keep shared-split clinical endpoints AND all neurodegenerative seed
    # diseases so drug→disease eval uses the same 79-candidate pool.
    must_keep: set[str] = set(seeds["diseases"])
    for df in (train, val, test):
        if df.height:
            must_keep |= set(df["drug"].to_list()) | set(df["disease"].to_list())
    print(f"must_keep: {len(must_keep)} (incl. {len(seeds['diseases'])} seed diseases)")

    rand_nodes, rand_edges, rand_stats = random_size_matched_subgraph(
        full_nodes,
        full_edges,
        n_nodes_target=n_target,
        must_keep=must_keep,
        type_allow=prune_cfg.get("type_allow"),
        seed=args.rng_seed,
    )
    print("Random matched stats:", json.dumps(rand_stats, indent=2))

    keep = set(rand_nodes["id"].to_list())
    split = apply_clinical_split(
        rand_edges,
        train,
        val,
        test,
        keep_nodes=keep,
        mask_eval_edges=bool(split_cfg.get("mask_eval_edges", True)),
    )
    print(
        "Random-matched split coverage: "
        f"train={split.train.height}/{train.height}, "
        f"val={split.val.height}/{val.height}, "
        f"test={split.test.height}/{test.height}"
    )
    _write_graph(
        ROOT / args.out,
        nodes=rand_nodes,
        edges=rand_edges,
        split=split,
        stats=rand_stats,
        clinical_relations=clinical_relations,
    )
    print("Done.")


if __name__ == "__main__":
    main()
