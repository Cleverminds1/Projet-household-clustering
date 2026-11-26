"""Relance du niveau 1 après exclusion des séquences de valeurs figées.

Usage dans votre pipeline existant, juste AVANT le filtre de complétude des jours :
    power_clean, masque = apply_frozen_filter(power_1min, min_minutes=60)
puis relancez exactement le même niveau 1 et enregistrez, par foyer, k, la silhouette
et la part de gain de is_weekend. Appelez ensuite summarize(avant, apres).
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def frozen_mask(power: pd.Series, min_minutes: int = 60) -> pd.Series:
    """True pour chaque minute appartenant à une séquence de plus de min_minutes valeurs identiques."""
    s = power
    change = s.ne(s.shift()) | s.isna()
    run_id = change.cumsum()
    run_len = s.groupby(run_id).transform("size")
    return (run_len > min_minutes) & s.notna()


def apply_frozen_filter(power: pd.Series, min_minutes: int = 60):
    """Renvoie la série avec NaN sur les minutes figées, et le masque correspondant."""
    m = frozen_mask(power, min_minutes)
    return power.mask(m), m


def summarize(avant: pd.DataFrame, apres: pd.DataFrame) -> dict:
    """avant/apres : index = foyer ; colonnes 'k', 'silhouette', 'w_share' (part de gain de is_weekend, en %)."""
    t = avant.join(apres, lsuffix="_avant", rsuffix="_apres")
    rho, _ = spearmanr(t["silhouette_avant"], t["silhouette_apres"])
    return {
        "tableau": t,
        "foyers_k_change": int((t["k_avant"] != t["k_apres"]).sum()),
        "silhouette_mediane": (t["silhouette_avant"].median(), t["silhouette_apres"].median()),
        "correlation_rang_silhouette": rho,
        "w_share_moyenne": (t["w_share_avant"].mean(), t["w_share_apres"].mean()),
    }


if __name__ == "__main__":  # test rapide sur données synthétiques
    idx = pd.date_range("2014-01-01", periods=1440 * 3, freq="min")
    x = pd.Series(np.random.default_rng(0).gamma(2, 0.3, len(idx)), index=idx)
    x.iloc[1000:1200] = 2.3          # 200 minutes figées
    x.iloc[2000:2030] = 1.1          # 30 minutes identiques : conservées
    out, m = apply_frozen_filter(x)
    assert m.sum() == 200 and out.isna().sum() == 200
    print("ok : 200 minutes figées détectées, séquence de 30 min conservée")
