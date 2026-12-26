"""CSV exports of a batch (SPEC 7.5): the groups table and the species list, UTF-8 with BOM so
Excel opens the Chinese text correctly."""
from __future__ import annotations

import csv
import logging
import os
import threading
from datetime import datetime
from pathlib import Path

from .batches import decision_state, members

log = logging.getLogger(__name__)

GROUP_COLUMNS = ["group_id", "confidence", "calibrated", "decision_status", "decided_sci", "decided_cn",
                 "top1_sci", "top1_cn", "family", "family_cn", "share", "evidence", "n_photos",
                 "first_time", "lat", "lng", "photos", "moved_to"]
SPECIES_COLUMNS = ["accepted", "cn", "family", "family_cn", "n_groups", "n_photos", "status"]


KIND_ZH = {"groups": "鉴定组表", "species": "物种名录"}


def _dest_file(dest, results: dict, kind: str) -> Path:
    """dest may be a .csv file or a folder (then a default file name is used).

    In the batch's own photo folder the file is named "鉴定组表_<time>.csv" (the folder already says
    which batch it is); anywhere else (the data folder's exports) the batch id leads the name."""
    dest = Path(dest)
    if dest.suffix.lower() == ".csv" and not dest.is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    folder = results.get("folder") or ""
    if folder and os.path.normcase(os.path.normpath(folder)) == os.path.normcase(os.path.normpath(str(dest))):
        return dest / f"{KIND_ZH.get(kind, kind)}_{stamp}.csv"
    bid = results.get("batch_id") or os.path.basename(os.path.normpath(folder)) or "batch"
    return dest / f"{bid}-{kind}-{stamp}.csv"


def _write(path: Path, columns: list[str], rows: list[dict]) -> Path:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


def _names_match(c: dict, sci: str) -> bool:
    return sci in (c.get("sci"), c.get("accepted")) or sci in (c.get("aliases") or [])


def _decided_candidate(group: dict, d: dict | None) -> dict | None:
    """The candidate the decision points at, else None. cand:N is trusted only when that candidate
    is still the chosen species: candidates can be re-ranked after the choice was made (a moved
    group is not remapped), so otherwise the one with the same name is looked up."""
    cands = group.get("candidates") or []
    if not isinstance(d, dict):
        return None
    choice = str(d.get("choice") or "")
    sci = (d.get("sci") or "").strip()
    if choice.startswith("cand:"):
        try:
            i = int(choice[5:])
        except ValueError:
            i = -1
        if 0 <= i < len(cands) and (not sci or _names_match(cands[i], sci)):
            return cands[i]
    if sci:
        return next((c for c in cands if _names_match(c, sci)), None)
    return None


def _resolved(sci: str, resolver) -> dict:
    """Accepted name and family for a species typed by hand (no candidate to copy them from)."""
    if resolver is None or not sci:
        return {}
    try:
        acc = resolver.accepted(sci) or {}
        family = acc.get("family") or ""
        family_cn = resolver.chinese_family(family) if family else ""
    except Exception:  # resolver unavailable: export the name as typed
        log.exception("cannot resolve %r for the export", sci)
        return {}
    return {"accepted": acc.get("name") or "", "family": family, "family_cn": family_cn or ""}


def _evidence(c: dict | None) -> str:
    if not c:
        return ""
    return "; ".join(f"{label} {float(e['p']):.2f}#{e.get('rank', '')}" if e.get("p") is not None
                     else f"{label}#{e.get('rank', '')}"         # the LLM's pick carries no score
                     for label, e in (c.get("evidence") or {}).items() if isinstance(e, dict))


def _moved_to(d: dict | None) -> list[str]:
    """Folders the group's photos are in after the move, including photos confirmed in place."""
    if not isinstance(d, dict):
        return []
    dests = [pair[1] for pair in d.get("moved") or [] if isinstance(pair, (list, tuple)) and len(pair) == 2]
    dests += [p for p in d.get("in_place") or [] if isinstance(p, str)]
    out: list[str] = []
    for p in dests:
        folder = os.path.dirname(p)
        if folder and folder not in out:
            out.append(folder)
    return out


def export_groups_csv(results: dict, decisions: dict, dest: Path, resolver=None) -> Path:
    """One row per group with its decision, top candidate, evidence, time, GPS and photos. Groups
    whose photos were all deleted are left out.
    ``resolver`` (names.NameResolver) fills in the family of species typed by hand."""
    rows = []
    for g in results.get("groups") or []:
        d = decisions.get(str(g.get("id")))
        state = decision_state(d)
        if state == "deleted":
            continue
        cands = g.get("candidates") or []
        top = cands[0] if cands else {}
        decided = state in ("moved", "selected")
        # family / share / evidence describe the chosen species, or the top candidate when undecided
        ref = (_decided_candidate(g, d) or _resolved((d.get("sci") or "").strip(), resolver)) if decided else top
        photos = members(g, d)
        times = sorted(p["time"] for p in photos if p.get("time"))
        gps = next((p["gps"] for p in photos if p.get("gps")), None)
        moved_to = _moved_to(d)
        rows.append({
            "group_id": g.get("id"),
            "confidence": g.get("confidence", ""),
            "calibrated": "" if g.get("calibrated") is None else str(bool(g.get("calibrated"))).lower(),
            "decision_status": state,
            "decided_sci": d.get("sci", "") if decided else "",
            "decided_cn": d.get("cn", "") if decided else "",
            "top1_sci": top.get("sci", ""),
            "top1_cn": top.get("cn", ""),
            "family": ref.get("family", ""),
            "family_cn": ref.get("family_cn", ""),
            "share": ref.get("share", ""),
            "evidence": _evidence(ref),
            "n_photos": len(photos),
            "first_time": times[0] if times else "",
            "lat": gps[0] if gps else "",
            "lng": gps[1] if gps else "",
            "photos": " | ".join(p.get("path", "") for p in photos),
            "moved_to": " | ".join(moved_to),
        })
    return _write(_dest_file(dest, results, "groups"), GROUP_COLUMNS, rows)


def export_species_csv(results: dict, decisions: dict, dest: Path, resolver=None) -> Path:
    """Species list of the groups that were selected or moved (accepted name, family, counts).
    ``resolver`` gives species typed by hand their accepted name and family."""
    species: dict[str, dict] = {}
    for g in results.get("groups") or []:
        d = decisions.get(str(g.get("id")))
        state = decision_state(d)
        if state not in ("moved", "selected"):
            continue
        sci = (d.get("sci") or "").strip()
        if not sci:
            continue
        c = _decided_candidate(g, d) or _resolved(sci, resolver)
        accepted = c.get("accepted") or c.get("sci") or sci
        row = species.setdefault(accepted, {"accepted": accepted, "cn": d.get("cn") or c.get("cn", ""),
                                            "family": c.get("family", ""), "family_cn": c.get("family_cn", ""),
                                            "n_groups": 0, "n_photos": 0, "_states": set()})
        row["n_groups"] += 1
        row["n_photos"] += len(members(g, d))
        row["_states"].add(state)
        for k in ("cn", "family", "family_cn"):
            if not row[k]:
                row[k] = (d.get("cn") if k == "cn" else None) or c.get(k, "")
    rows = []
    for row in sorted(species.values(), key=lambda r: (r["family"] or "~", r["accepted"])):
        states = row.pop("_states")
        row["status"] = "moved" if states == {"moved"} else "selected" if states == {"selected"} else "moved+selected"
        rows.append(row)
    return _write(_dest_file(dest, results, "species"), SPECIES_COLUMNS, rows)
