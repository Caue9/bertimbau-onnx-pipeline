#!/usr-bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

def main():
    """
    Função principal que lê um CSV, divide-o em conjuntos de treino, validação e teste
    de forma estratificada e salva os resultados.
    """
    ap = argparse.ArgumentParser(description="Shuffle + Split estratificado por (author_role,target_type,label).")
    ap.add_argument("--csv", required=True, help="CSV de entrada (idealmente já balanceado).")
    ap.add_argument("--outdir", default="./splits", help="Pasta de saída (será criada). Default: ./splits")
    ap.add_argument("--train", type=float, default=0.8, help="Proporção para o conjunto de treino (default 0.8)")
    ap.add_argument("--val",   type=float, default=0.1, help="Proporção para o conjunto de validação (default 0.1)")
    ap.add_argument("--test",  type=float, default=0.1, help="Proporção para o conjunto de teste (default 0.1)")
    ap.add_argument("--seed",  type=int, default=42, help="Seed para reprodutibilidade (default 42)")
    args = ap.parse_args()

    # Valida se as proporções somam 1.0
    if abs(args.train + args.val + args.test - 1.0) > 1e-6:
        raise SystemExit("❌ ERRO: As proporções de --train, --val e --test devem somar exatamente 1.0")

    # Configura os caminhos de entrada e saída
    in_path = Path(args.csv).resolve()
    outdir  = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    # Carrega e prepara o DataFrame
    df = pd.read_csv(in_path)
    df.columns = [c.strip().lower() for c in df.columns]
    for c in ["author_role","target_type","label"]:
        if c not in df.columns:
            raise SystemExit(f"❌ Coluna obrigatória ausente: {c}")

    # 1) Embaralha o dataset globalmente para garantir a aleatoriedade
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    # 2) Cria a chave de estratificação combinando as três colunas
    df["_stratum"] = (
        df["author_role"].astype(str).str.strip().str.lower() + " | " +
        df["target_type"].astype(str).str.strip().str.lower() + " | " +
        df["label"].astype(str).str.strip().str.lower()
    )

    # 3) Primeiro split estratificado: treino vs. temporário (val+test)
    y = df["_stratum"]
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(1 - args.train), random_state=args.seed)
    train_idx, temp_idx = next(sss1.split(df, y))
    
    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df  = df.iloc[temp_idx].reset_index(drop=True)

    # 4) Segundo split estratificado: validação vs. teste
    # A proporção de validação é calculada em relação ao conjunto temporário
    validation_ratio = args.val / (args.val + args.test)
    y_temp = temp_df["_stratum"]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=(1 - validation_ratio), random_state=args.seed)
    val_idx, test_idx = next(sss2.split(temp_df, y_temp))

    val_df  = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    # Limpa a coluna auxiliar de estratificação de todos os dataframes
    for d in (train_df, val_df, test_df):
        d.drop(columns=["_stratum"], inplace=True, errors="ignore")

    # 5) Salva os arquivos CSV de saída
    (outdir/"train.csv").write_text(train_df.to_csv(index=False), encoding='utf-8')
    (outdir/"val.csv").write_text(val_df.to_csv(index=False), encoding='utf-8')
    (outdir/"test.csv").write_text(test_df.to_csv(index=False), encoding='utf-8')

    print(f"✅ Arquivos de split salvos com sucesso na pasta: {outdir}")
    print(f"   - {outdir/'train.csv'}")
    print(f"   - {outdir/'val.csv'}")
    print(f"   - {outdir/'test.csv'}")

    # 6) Salva os relatórios de contagem para verificação
    def generate_report(d):
        return (
            d.groupby(["author_role","target_type","label"])
             .size().reset_index(name="n")
             .pivot_table(index=["author_role","target_type"], columns="label", values="n", fill_value=0)
             .reset_index()
        )
    
    rep(df, "all", outdir)
    rep(train_df, "train", outdir)
    rep(val_df, "val", outdir)
    rep(test_df, "test", outdir)

    print(f"📊 Relatórios de contagem salvos em: {outdir}")
    
    # 7) Imprime um resumo final com as contagens
    print("\n=== Resumo das Amostras ===")
    print(f"Treino:    {len(train_df)} ({len(train_df)/len(df):.0%})")
    print(f"Validação: {len(val_df)} ({len(val_df)/len(df):.0%})")
    print(f"Teste:     {len(test_df)} ({len(test_df)/len(df):.0%})")
    print(f"--------------------")
    print(f"Total:     {len(df)}")

def rep(d, name, outdir):
    """Função auxiliar para gerar e salvar um relatório de contagem."""
    report_df = (
        d.groupby(["author_role","target_type","label"])
         .size().reset_index(name="n")
         .pivot_table(index=["author_role","target_type"], columns="label", values="n", fill_value=0)
         .reset_index()
    )
    report_df.to_csv(outdir/f"report_{name}.csv", index=False)

if __name__ == "__main__":
    main()