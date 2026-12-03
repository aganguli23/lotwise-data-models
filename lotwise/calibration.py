"""Reverse-value a development-site sale straight from its dev_site_sales row (no geocoding), for batch calibration."""
from . import db
from .engines import reverse_value


def subject_from_sale(r: dict) -> dict:
    return {"ok": True, "label": f"{r.get('primary_bbl')} ({r.get('sale_date')})", "bbl": r.get("primary_bbl"),
            "sale_id": r["sale_id"], "lat": r["lat"], "lon": r["lon"], "nta_code": r.get("nta_code"),
            "borough": r.get("borough_name"), "zonedist1": r.get("zonedist1"), "max_far": float(r.get("max_far") or 0),
            "bsf": float(r.get("bsf") or 0), "mih": r.get("mih"), "subway_dist_m": r.get("subway_dist_m"),
            "ped": {"count": float(r["ped_count"])} if r.get("ped_count") is not None else None, "far_resolved": True,
            "lotfront": float(r["lotfront"]) if r.get("lotfront") is not None else None}


def reverse_from_sale(r: dict, created_by: str) -> dict | None:
    subj = subject_from_sale(r)
    if not subj["bsf"]:
        return None
    rv = reverse_value(subj, float(r["sale_price"]), str(r["sale_date"]), structure="fee")
    if not rv["comps"]:
        return None
    rid = db.run("""INSERT INTO calibration_runs (created_by, subject, sale_price, sale_date, base_ppbsf, comps, implied, notes)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,'batch from sold development-site comps') RETURNING id""",
                 (created_by, db.J({**subj, "structure": "fee"}), r["sale_price"], r["sale_date"], rv["base_ppbsf"],
                  db.J(rv["comps"]), db.J(rv["implied"])))["id"]
    return {"id": rid, "sale_id": r["sale_id"], "nta_code": subj["nta_code"],
            "implied_nta_multiple": rv["implied"]["fee"]["implied_nta_multiple"]}
