#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import json

def normalize_text(s: pd.Series) -> pd.Series:
    """Converte a série para string, remove espaços e coloca em minúsculas."""
    return s.astype(str).str.strip().str.lower()

def build_parser():
    """Constrói o parser de argumentos da linha de comando."""
    p = argparse.ArgumentParser(
        description="Gera plano de balanceamento por (author_role × target_type × label) e aplica downsample onde sobra."
    )
    p.add_argument("--csv", required=True, help="Caminho do CSV de entrada.")
    p.add_argument("--out-report", default="balance_plan_by_pair.csv",
                   help="CSV de saída com o plano de ação (default: balance_plan_by_pair.csv)")
    p.add_argument("--out-downsample", default="dataset_downsampled_by_pair.csv",
                   help="CSV de saída com dataset após downsample por par (default: dataset_downsampled_by_pair.csv)")
    p.add_argument("--target-per-label", type=int, default=100,
                   help="Meta de exemplos por label dentro de cada (author_role × target_type). Ex.: 100.")
    p.add_argument("--mapeamentos", type=str, default=None,
                   help="(Opcional) Caminho para um arquivo JSON com mapeamentos de sinônimos para as colunas.")
    p.add_argument("--label-col", default="label", help="Nome da coluna de label (default: label)")
    p.add_argument("--role-col", default="author_role", help="Nome da coluna de autor (default: author_role)")
    p.add_argument("--targettype-col", default="target_type", help="Nome da coluna de alvo (default: target_type)")
    p.add_argument("--text-col", default=None, help="(Opcional) Nome da coluna de texto; não é usado no plano, só preservado.")
    p.add_argument("--seed", type=int, default=42, help="Seed para amostragem (default: 42)")
    return p

def standardize_columns(df: pd.DataFrame, role_col: str, targettype_col: str, mappings: dict = None):
    """
    Normaliza as colunas de role e target e aplica mapeamentos de sinônimos de um arquivo JSON.
    Ignora chaves que começam com '_' no arquivo de mapeamentos.
    """
    df[role_col] = normalize_text(df[role_col])
    df[targettype_col] = normalize_text(df[targettype_col])

    if mappings:
        print("Aplicando mapeamentos de sinônimos do arquivo JSON...")
        
        def get_clean_mapping(mapping_dict):
            if not isinstance(mapping_dict, dict): return {}
            return {k: v for k, v in mapping_dict.items() if not k.startswith("_")}

        if role_col in mappings:
            clean_role_map = get_clean_mapping(mappings[role_col])
            df[role_col] = df[role_col].replace(clean_role_map)
            
        if targettype_col in mappings:
            clean_target_map = get_clean_mapping(mappings[targettype_col])
            df[targettype_col] = df[targettype_col].replace(clean_target_map)

    return df

def compute_counts(df: pd.DataFrame, role_col: str, targettype_col: str, label_col: str) -> pd.DataFrame:
    """Calcula a contagem de amostras por (role, target, label)."""
    triplet = (
        df.groupby([role_col, targettype_col, label_col], dropna=False)
          .size()
          .reset_index(name="n")
    )
    return triplet

# --- FUNÇÃO MODIFICADA ---
def make_plan(triplet_counts: pd.DataFrame, target_per_label: int,
              role_col: str, targettype_col: str, label_col: str) -> pd.DataFrame:
    """Cria um plano de balanceamento comparando contagens atuais com a meta."""
    pairs = triplet_counts[[role_col, targettype_col]].drop_duplicates()
    labels = sorted(triplet_counts[label_col].dropna().astype(str).unique().tolist())

    full_index = pairs.assign(key=1).merge(
        pd.DataFrame({label_col: labels, "key":[1]*len(labels)}),
        on="key", how="outer"
    ).drop(columns=["key"])

    merged = full_index.merge(triplet_counts, on=[role_col, targettype_col, label_col], how="left")
    merged["n"] = merged["n"].fillna(0).astype(int)

    merged["target"] = target_per_label
    merged["delta"] = merged["target"] - merged["n"]
    
    # --- LÓGICA DE AÇÃO APRIMORADA ---
    conditions = [
        merged["delta"] > 0,  # Precisa aumentar
        merged["delta"] < 0   # Precisa diminuir
    ]
    choices = [
        "AUMENTAR(+" + merged["delta"].astype(int).astype(str) + ")",
        "DIMINUIR(" + merged["delta"].astype(int).astype(str) + ")"
    ]
    merged["acao"] = np.select(conditions, choices, default="OK")
    
    plan = merged.sort_values([role_col, targettype_col, label_col]).reset_index(drop=True)
    return plan

def apply_downsample_by_pair(df: pd.DataFrame, plan: pd.DataFrame,
                             role_col: str, targettype_col: str, label_col: str, seed: int) -> pd.DataFrame:
    """
    Aplica downsampling no dataset, mantendo no máximo 'target' exemplos por (role,target,label).
    """
    rng = np.random.default_rng(seed)
    parts = []

    target_lookup = (plan[[role_col, targettype_col, label_col, "target"]]
                     .drop_duplicates()
                     .set_index([role_col, targettype_col, label_col])["target"]
                     .to_dict())

    for (role, tgt, lbl), g in df.groupby([role_col, targettype_col, label_col]):
        target = target_lookup.get((str(role), str(tgt), str(lbl)))
        if target is None:
            parts.append(g)
            continue
        if len(g) <= target:
            parts.append(g)
        else:
            idx = rng.choice(g.index.to_numpy(), size=target, replace=False)
            parts.append(g.loc[idx])

    out = pd.concat(parts, ignore_index=False).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out

def main():
    """Função principal que orquestra a execução do script."""
    args = build_parser().parse_args()
    
    in_path = Path(args.csv)
    if not in_path.exists():
        raise FileNotFoundError(f"CSV não encontrado: {in_path}")
    df = pd.read_csv(in_path)
    df.columns = [c.strip().lower() for c in df.columns]

    for c in [args.label_col, args.role_col, args.targettype_col]:
        if c not in df.columns:
            raise ValueError(f"Coluna obrigatória ausente: '{c}'")
    
    mappings = None
    if args.mapeamentos:
        try:
            with open(args.mapeamentos, "r", encoding="utf-8") as f:
                mappings = json.load(f)
        except Exception as e:
            print(f"AVISO: Não foi possível carregar ou ler o arquivo de mapeamentos: {e}")

    df = standardize_columns(
        df,
        role_col=args.role_col,
        targettype_col=args.targettype_col,
        mappings=mappings
    )

    triplet = compute_counts(df, args.role_col, args.targettype_col, args.label_col)
    plan = make_plan(triplet, args.target_per_label,
                     role_col=args.role_col, targettype_col=args.targettype_col, label_col=args.label_col)
    plan_out = Path(args.out_report)
    plan.to_csv(plan_out, index=False)
    print(f"[OK] Plano de balanceamento salvo em: {plan_out.resolve()}")
    
    downsampled = apply_downsample_by_pair(
        df, plan,
        role_col=args.role_col, targettype_col=args.targettype_col, label_col=args.label_col,
        seed=args.seed
    )
    ds_out = Path(args.out_downsample)
    downsampled.to_csv(ds_out, index=False)
    print(f"[OK] Dataset com downsampling salvo em: {ds_out.resolve()}")

    post = (
        downsampled.groupby([args.role_col, args.targettype_col, args.label_col])
        .size().reset_index(name="n")
        .pivot_table(index=[args.role_col, args.targettype_col], columns=args.label_col, values="n", fill_value=0)
        .reset_index()
    )
    print("\n=== Resumo pós-downsample (primeiras linhas) ===")
    with pd.option_context("display.max_rows", 30, "display.max_columns", 20):
        print(post.head(20).to_string(index=False))

    sum_plan = plan.assign(
        cortar = plan["delta"].clip(upper=0).abs(),
        aumentar = plan["delta"].clip(lower=0)
    )
    total_cortes = int(sum_plan["cortar"].sum())
    total_aumentos = int(sum_plan["aumentar"].sum())
    print(f"\nResumo do plano: cortar {total_cortes} amostras; gerar {total_aumentos} amostras novas (augment).")
    print("OBS: O arquivo downsampled contém apenas os cortes; os aumentos (se necessários) precisam ser gerados por você.")

if __name__ == "__main__":
    main()