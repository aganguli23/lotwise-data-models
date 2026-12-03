"""Write the fitted final_simple model into package/lotwise_model.py as plain numbers (Stage 3 of the integration lab).

Reads the trained models from this repo and the database they were fitted on:
  - lotwise/model_store/simple_picker.json   k-means segment centroids + the comp-weight regression (models/train_simple_picker.py)
  - lotwise/model_store/profile_vocab.json   where each segment feature sits in a lot's stored profile vector
  - nta_structure_multiples, structure_factors and model_registry 'structure_lot_*'   the air rights and ground lease
    multiples (ridge linear regression, lotwise/calibrate_v2.py) and their lot part
The app never runs this script: it only receives the generated file.

  LOTWISE_DATABASE_URL=postgresql:///lotwise_simple .venv/bin/python package/export_model.py
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LOTWISE_DATABASE_URL", "postgresql:///lotwise_simple")
from lotwise import db  # noqa: E402
from lotwise.engines import lotmult, params  # noqa: E402

STORE = ROOT / "lotwise" / "model_store"


def r(x, n=6):
    return round(float(x), n)


def main():
    db.pool.open()
    m = json.loads((STORE / "simple_picker.json").read_text())
    vocab = json.loads((STORE / "profile_vocab.json").read_text())
    cols = vocab["columns"] if isinstance(vocab, dict) else vocab
    vec_index = [cols.index(f) for f in m["cluster_features"]]
    nta = {}
    for row in db.all("SELECT nta_code, structure, multiple FROM nta_structure_multiples ORDER BY nta_code"):
        nta.setdefault(row["structure"], {})[row["nta_code"]] = r(row["multiple"], 5)
    level = {row["structure"]: r(row["factor"], 5) for row in db.all("SELECT structure, factor FROM structure_factors WHERE NOT is_placeholder")}
    lot = {}
    for s in ("air_rights", "ground_lease"):
        lm = params.structure_lot_model(s)
        lot[s] = {"mean": [r(x) for x in lm["mean"]], "sd": [r(x) for x in lm["sd"]], "beta": [r(x) for x in lm["beta"]]}
    sr = params.setting("structure_rules")
    out = [
        f'"""Lotwise final_simple fitted model, {m["version"]} (written by package/export_model.py, do not edit by hand).',
        "",
        "Plain numbers and arithmetic only: no packages. Three fitted pieces:",
        "  1. k-means market segments: a lot belongs to the nearest of the CENTROIDS (standardized segment features).",
        "  2. comp-weight regression: a comp's weight is softmax(-BETA . z) over its standardized differences from the lot.",
        "  3. air rights and ground lease multiples: the broker default shifted per neighborhood (NTA) and by lot features,",
        '     clipped to hard caps. Land $/BSF itself has no multiple."""',
        "import math",
        "",
        f"VERSION = {m['version']!r}",
        "",
        "# 1. market segments (k-means)",
        f"SEGMENT_FEATURES = {m['cluster_features']!r}",
        f"SEGMENT_VEC_INDEX = {vec_index!r}   # position of each feature in a lot's stored profile vector (lot_profiles.vec, 0-based)",
        f"SEGMENT_LOG_FEATURES = {sorted(m['log_features'])!r}   # log1p before standardizing",
        f"SEGMENT_MEAN = {[r(x) for x in m['cluster_mean']]!r}",
        f"SEGMENT_SD = {[r(x) for x in m['cluster_std']]!r}",
        f"CENTROIDS = {[[r(x) for x in c] for c in m['centroids']]!r}",
        f"SEGMENT_ORDER = {m['cluster_order']!r}   # for each segment, segments from nearest to farthest (comp search widens along it)",
        "",
        "# 2. comp weights (linear regression on comp-vs-lot differences)",
        f"PAIR_FEATURES = {m['pair_features']!r}",
        f"PAIR_MEAN = {[r(x) for x in m['pair_mean']]!r}",
        f"PAIR_SD = {[r(x) for x in m['pair_std']]!r}",
        f"BETA = {[r(x) for x in m['beta']]!r}",
        "",
        "# 3. air rights / ground lease multiples (ridge linear regression, capped)",
        f"DEFAULT_MULTIPLE = {dict((k, v) for k, v in params.PRIORS.items() if k != 'fee')!r}",
        f"CAPS = {dict((k, list(v)) for k, v in params.STRUCTURE_CAPS.items())!r}",
        f"LEVEL = {level!r}   # used when a lot's NTA has no multiple",
        f"NTA_MULTIPLE = {nta!r}",
        f"LOT_FEATURES = {lotmult.FEATURES!r}",
        f"LOT_PART = {lot!r}",
        f"STRUCTURE_RULES = {{'k': {sr['k']}, 'max_km': {sr['max_km']}, 'window_years': {sr['window_years']}, "
        f"'anchor_k': {sr['anchor_k']!r}, 'band_log': {sr['band_log']!r}}}",
        "",
        "",
        "def segment(profile_vec):",
        '    """Market segment of a lot from its stored profile vector: index of the nearest centroid."""',
        "    z = []",
        "    for f, i, mu, sd in zip(SEGMENT_FEATURES, SEGMENT_VEC_INDEX, SEGMENT_MEAN, SEGMENT_SD):",
        "        x = float(profile_vec[i] or 0.0)",
        "        if f in SEGMENT_LOG_FEATURES:",
        "            x = math.log1p(max(x, 0.0))",
        "        z.append((x - mu) / sd)",
        "    d = [sum((a - b) ** 2 for a, b in zip(z, c)) for c in CENTROIDS]",
        "    return min(range(len(d)), key=d.__getitem__)",
        "",
        "",
        "def comp_score(pair):",
        '    """Score of one candidate comp from its 13 difference features (dict). Higher = more weight."""',
        "    z = [(pair[f] - mu) / sd for f, mu, sd in zip(PAIR_FEATURES, PAIR_MEAN, PAIR_SD)]",
        "    return 0.6 * -sum(b * x for b, x in zip(BETA, z))",
        "",
        "",
        "def comp_weights(scores):",
        '    """Weights of the chosen comps: softmax(score / 0.6), so weight is proportional to exp(-BETA . z)."""',
        "    top = max(scores)",
        "    ex = [math.exp((s - top) / 0.6) for s in scores]",
        "    t = sum(ex)",
        "    return [e / t for e in ex]",
        "",
        "",
        "def lot_features(lot):",
        '    """The lot part inputs: log BSF, max FAR, log frontage, log subway distance, zoning family, MIH, log foot traffic."""',
        "    def num(v):",
        "        try:",
        "            return float(v) if v is not None else None",
        "        except (TypeError, ValueError):",
        "            return None",
        "    bsf, far, front, sub, ped = (num(lot.get(k)) for k in ('bsf', 'max_far', 'lotfront', 'subway_dist_m', 'ped_count'))",
        "    fam = lot.get('zoning_family') or ''",
        "    return [math.log(bsf) if bsf and bsf > 0 else None, far if far and far > 0 else None,",
        "            math.log(front) if front and front > 0 else None, math.log(sub + 50) if sub is not None and sub >= 0 else None,",
        "            1.0 if fam == 'Commercial' else 0.0, 1.0 if fam == 'Manufacturing' else 0.0, 1.0 if fam.startswith('Mixed') else 0.0,",
        "            1.0 if str(lot.get('mih') or '').upper().startswith('Y') else 0.0,",
        "            math.log(ped + 100) if ped is not None and ped >= 0 else None]",
        "",
        "",
        "def structure_multiple(structure, nta_code, lot):",
        '    """Air rights: price per SF as a share of land $/BSF. Ground lease: year-1 rent as a share of land value."""',
        "    area = NTA_MULTIPLE.get(structure, {}).get(nta_code, LEVEL.get(structure, DEFAULT_MULTIPLE[structure]))",
        "    p = LOT_PART[structure]",
        "    z = [0.0 if v is None else (v - mu) / sd for v, mu, sd in zip(lot_features(lot), p['mean'], p['sd'])]",
        "    m = area * math.exp(sum(b * v for b, v in zip(p['beta'], z)))",
        "    lo, hi = CAPS[structure]",
        "    return min(hi, max(lo, m))",
        "",
    ]
    (HERE / "lotwise_model.py").write_text("\n".join(out))
    print(f"wrote package/lotwise_model.py ({m['version']}, {len(m['centroids'])} segments, "
          f"{sum(len(v) for v in nta.values())} NTA multiples)")


if __name__ == "__main__":
    main()
