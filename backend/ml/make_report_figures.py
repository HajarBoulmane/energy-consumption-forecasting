"""E1 - python -m ml.make_report_figures
Génère les figures du rapport (PNG, 150 dpi) dans docs/report_figures/."""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.preprocessing import HOURLY_PATH, ML_DIR, TARGET, load_meta, load_raw, prepare_datasets

OUT = ML_DIR.parents[1] / "docs" / "report_figures"
LOG = ML_DIR.parent / "experiments.log"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print("  ok :", name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Chargement des données brutes (peut prendre 30 s)...")
    raw = load_raw()[TARGET].astype(float)
    cleaned = pd.read_csv(HOURLY_PATH, index_col=0, parse_dates=True)["power"]
    raw_hourly = raw.resample("h").mean()

    # 1) Une semaine à la minute
    start = pd.Timestamp("2007-01-08")
    if start < raw.index[0] or start > raw.index[-1] - pd.Timedelta(days=7):
        start = raw.index[0].normalize() + pd.Timedelta(days=1)
    week = raw[start: start + pd.Timedelta(days=7)]
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(week.index, week.values, lw=0.6)
    ax.set(title=f"Consommation à la minute, une semaine (à partir du {start.date()})", ylabel="kW")
    save(fig, "fig01_semaine.png")

    # 2) Profil moyen sur 24 h : semaine vs week-end
    fig, ax = plt.subplots(figsize=(8, 3.5))
    wk = cleaned.index.dayofweek >= 5
    cleaned[~wk].groupby(cleaned.index[~wk].hour).mean().plot(ax=ax, label="jours de semaine", marker="o")
    cleaned[wk].groupby(cleaned.index[wk].hour).mean().plot(ax=ax, label="week-end", marker="o")
    ax.set(title="Consommation moyenne selon l'heure de la journée", xlabel="heure", ylabel="kW")
    ax.set_xticks(range(0, 24, 2)); ax.legend()
    save(fig, "fig02_profil_horaire.png")

    # 3) Valeurs manquantes par jour
    na_day = raw.isna().resample("D").sum()
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.bar(na_day.index, na_day.values, width=1.0)
    ax.set(title=f"Mesures manquantes par jour ({raw.isna().mean() * 100:.2f} % au total)",
           ylabel="minutes manquantes")
    save(fig, "fig03_valeurs_manquantes.png")

    # 4) Comblement du plus long trou : brut vs nettoyé
    gaps = raw_hourly.isna()
    if gaps.any():
        run = (gaps != gaps.shift()).cumsum()
        longest = gaps.groupby(run).sum().idxmax()
        g = gaps[run == longest].index
        a, b = g[0] - pd.Timedelta(days=3), g[-1] + pd.Timedelta(days=3)
        fig, ax = plt.subplots(figsize=(11, 3.5))
        ax.plot(cleaned[a:b], color="tab:orange", label="après nettoyage")
        ax.plot(raw_hourly[a:b], color="tab:blue", label="brute")
        ax.set(title=f"Plus long trou : {len(g)} heures manquantes", ylabel="kW"); ax.legend()
        save(fig, "fig04_comblement_trou.png")

    # 5) Découpage chronologique
    meta = load_meta()
    data, _ = prepare_datasets(cleaned, window=meta["window"])
    fig, ax = plt.subplots(figsize=(11, 3))
    for name, color in zip(("train", "val", "test"), ("tab:blue", "tab:orange", "tab:green")):
        a, b = data["bounds"][name]
        ax.plot(cleaned.iloc[a:b], color=color, lw=0.5,
                label=f"{name} ({cleaned.index[a].date()} → {cleaned.index[b - 1].date()})")
    ax.set(title="Découpage chronologique train / validation / test", ylabel="kW"); ax.legend(loc="upper right")
    save(fig, "fig05_decoupage.png")

    # 6) Courbes d'apprentissage (lues dans experiments.log)
    key = f"'window': {meta['window']}, 'cell': '{meta['cell']}', 'units': {meta['units']}"
    done = False
    if LOG.exists():
        for block in LOG.read_text(errors="ignore").split("##### ")[1:]:
            if key in block.splitlines()[0]:
                pairs = re.findall(r"- loss: ([\d.]+) - val_loss: ([\d.]+)", block)
                if pairs:
                    tr, va = zip(*[(float(x), float(y)) for x, y in pairs])
                    fig, ax = plt.subplots(figsize=(7, 3.5))
                    ax.plot(range(1, len(tr) + 1), tr, label="entraînement")
                    ax.plot(range(1, len(va) + 1), va, label="validation")
                    ax.set(title=f"Courbes d'apprentissage ({meta['cell'].upper()}, fenêtre {meta['window']} h)",
                           xlabel="epoch", ylabel="MAE (valeurs normalisées)"); ax.legend()
                    save(fig, "fig06_courbes_apprentissage.png")
                    done = True
    if not done:
        print("  !! fig06 ignorée : pas de courbes trouvées pour ce modèle dans", LOG)

    # 7) Architecture du modèle (model.summary)
    from ml.train import build_model
    lines = []
    build_model(window=meta["window"], units=meta["units"], cell=meta["cell"]).summary(
        print_fn=lambda s, **k: lines.append(s))
    fig = plt.figure(figsize=(8, 0.22 * len(lines) + 0.6))
    fig.text(0.02, 0.97, "\n".join(lines), family="monospace", fontsize=8.5, va="top")
    fig.savefig(OUT / "fig07_architecture_modele.png", dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("  ok : fig07_architecture_modele.png")

    print("\nFigures dans", OUT)


if __name__ == "__main__":
    main()