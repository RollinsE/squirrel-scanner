"""Scan summary and the printable scan report.

`scan_summary(results, cameras)` gives the numbers (used by the Results page and the report);
`report_html(...)` turns them into one self-contained HTML page that prints cleanly to PDF.
Everything follows the user's Yes / No answers, like the exports.
"""
from __future__ import annotations

import base64
import html
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .engine.scanner import PEOPLE, final_status, friendly_name

MODES = {"quick": "Quick check", "all": "Find every sighting", "track": "Find and track"}
LEVELS = {"strict": "Fewer false alarms", "balanced": "Balanced", "loose": "Catch more"}


def _dt(s: Optional[str]) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(s) if s else None
    except ValueError:
        return None


def _kept(f: Dict) -> List[Dict]:
    """Sightings that still stand after review (people left out)."""
    return [x for x in f["sightings"] if x.get("review") != "no" and x["name"].lower() not in PEOPLE]


def _counts_as_seen(x: Dict) -> bool:
    return x.get("review") == "yes" or (x["confident"] and x.get("review") is None) or \
        (x["confident"] and x.get("review") == "unsure")


def duration_text(seconds: Optional[float]) -> str:
    if seconds is None:
        return "–"
    s = int(round(seconds))
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m} min {s:02d} s" if m < 10 else f"{m} min"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


def scan_summary(res: Dict, cameras: Optional[Dict[str, Dict]] = None) -> Dict[str, Any]:
    target = res["target"]
    files = res["files"]
    finals = [final_status(f, target) for f in files]
    by_final = Counter(finals)

    seen = Counter()            # animal -> confirmed sightings (tracks)
    most = Counter()            # animal -> most at once in one file
    reviewed = Counter()        # yes / no / unsure
    to_review = 0
    for f in files:
        for x in f["sightings"]:
            if x["name"].lower() in PEOPLE:
                continue
            if x.get("review"):
                reviewed[x["review"]] += 1
            elif not x["confident"]:
                to_review += 1
        for x in _kept(f):
            if _counts_as_seen(x):
                seen[x["name"]] += 1
        for name, n in (f.get("counts") or {}).items():
            if name.lower() not in PEOPLE and any(x["name"] == name and _counts_as_seen(x) for x in _kept(f)):
                most[name] = max(most[name], n)

    started, finished = _dt(res.get("started")), _dt(res.get("finished"))
    times = [_dt(f.get("datetime")) for f in files]
    camera_times = sum(1 for f in files if f.get("time_source") == "camera" or f["kind"] == "photo")

    # Per camera
    cams: Dict[str, Dict] = {}
    for f, fin, t in zip(files, finals, times):
        c = cams.setdefault(f["camera"], {"camera": f["camera"], "files": 0, "with_target": 0, "sightings": 0,
                                          "check": 0, "first": None, "last": None})
        c["files"] += 1
        c["check"] += fin == "check"
        if fin == target:
            c["with_target"] += 1
            c["sightings"] += sum(1 for x in _kept(f) if x["name"] == target and _counts_as_seen(x))
            if t:
                c["first"] = min(c["first"] or t, t)
                c["last"] = max(c["last"] or t, t)
    cam_rows = []
    for c in sorted(cams.values(), key=lambda c: c["camera"].lower()):
        loc = (cameras or {}).get(c["camera"], {})
        cam_rows.append({**c, "first": c["first"].isoformat(timespec="minutes") if c["first"] else None,
                         "last": c["last"].isoformat(timespec="minutes") if c["last"] else None,
                         "lat": loc.get("lat"), "lon": loc.get("lon")})

    # Activity: files with the target by date and by hour of day
    by_day: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    by_hour = [0] * 24
    day_night = Counter()
    for f, fin, t in zip(files, finals, times):
        if not t:
            continue
        d = t.date().isoformat()
        by_day[d][0] += 1
        if fin == target:
            by_day[d][1] += 1
            by_hour[t.hour] += 1
            day_night["night" if f.get("night") else "day"] += 1

    scanned = [f for f in files if f.get("scan_seconds") is not None]
    frames = sum(f.get("frames_checked") or 0 for f in scanned)
    active = round(sum(f["scan_seconds"] for f in scanned), 1)
    return {
        "target": target, "target_name": friendly_name(target),
        "files": len(files), "videos": sum(f["kind"] == "video" for f in files),
        "photos": sum(f["kind"] == "photo" for f in files),
        "video_seconds": round(sum(f.get("duration") or 0 for f in files), 1),
        "with_target": by_final.get(target, 0), "check": by_final.get("check", 0),
        "empty": by_final.get("empty", 0), "errors": by_final.get("error", 0),
        "other": {friendly_name(k): v for k, v in by_final.items() if k not in (target, "check", "empty", "error")},
        "sightings": {friendly_name(k): v for k, v in seen.most_common()},
        "most_at_once": {friendly_name(k): v for k, v in most.items()},
        "reviewed": dict(reviewed), "to_review": to_review,
        "night_files": day_night.get("night", 0), "day_files": day_night.get("day", 0),
        "first_seen": min((t for t, fin in zip(times, finals) if t and fin == target), default=None),
        "last_seen": max((t for t, fin in zip(times, finals) if t and fin == target), default=None),
        "recorded_from": min((t for t in times if t), default=None),
        "recorded_to": max((t for t in times if t), default=None),
        "times_from_camera": camera_times,
        "cameras": cam_rows,
        "by_day": [{"date": d, "files": v[0], "with_target": v[1]} for d, v in sorted(by_day.items())],
        "by_hour": by_hour,
        "started": res.get("started"), "finished": res.get("finished"),
        "wall_seconds": max((finished - started).total_seconds(), active) if started and finished else None,
        "active_seconds": round(active, 1) if scanned else None,
        "per_file_seconds": round(active / len(scanned), 1) if scanned else None,
        "per_frame_ms": round(1000 * active / frames) if frames else None,
        "status": res.get("status"),
        "mode": MODES.get(res["settings"].get("mode"), res["settings"].get("mode")),
        "level": LEVELS.get(res["settings"].get("level"), res["settings"].get("level")),
        "model": res.get("model", {}).get("file"), "model_date": (res.get("model", {}).get("date") or "")[:10],
        "folder": res.get("folder"),
    }


def _status_label(x: Dict) -> str:
    r = x.get("review")
    if r == "yes":
        return "Confirmed by you"
    if r == "unsure":
        return "You weren't sure"
    if x["confident"]:
        return "Detected"
    return "Needs a look" + (f" ({x['note']})" if x.get("note") else "")


def _clock(sec: float) -> str:
    sec = max(0.0, float(sec or 0))
    return f"{sec:.1f} s" if sec < 60 else f"{int(sec // 60)} min {sec % 60:04.1f} s"


def detection_records(res: Dict, cameras: Optional[Dict[str, Dict]] = None) -> List[Dict]:
    """One record per sighting (one animal's visit in a video, or one animal in a photo), in time order.
    Sightings you answered No to are left out; people are left out."""
    from datetime import timedelta
    rows = []
    for f in res["files"]:
        base = _dt(f.get("datetime"))
        loc = (cameras or {}).get(f["camera"], {})
        for x in _kept(f):
            at = base + timedelta(seconds=x.get("start") or 0) if base else None
            rows.append({
                "at": at, "camera": f["camera"], "lat": loc.get("lat"), "lon": loc.get("lon"),
                "file": f["name"], "kind": f["kind"], "animal": friendly_name(x["name"]),
                "in_file": (f.get("counts") or {}).get(x["name"], 1),
                "start": x.get("start") or 0, "end": x.get("end") or 0,
                "seen_s": round(max(0.0, (x.get("end") or 0) - (x.get("start") or 0)), 1),
                "confidence": x["best_conf"], "status": _status_label(x),
                "counted": x.get("review") == "yes" or (x["confident"] and x.get("review") != "no"),
                "night": bool(f.get("night")), "snapshot": x.get("snapshot"),
                "time_source": f.get("time_source", "camera" if f["kind"] == "photo" else "file date"),
            })
    rows.sort(key=lambda r: (r["at"] or datetime.max, r["file"], r["start"]))
    for i, r in enumerate(rows, 1):
        r["record"] = i
    return rows


def _thumb(out_dir: Optional[Path], rel: Optional[str]) -> str:
    """Small embedded copy of a snapshot, so the report is one file that works anywhere."""
    if not out_dir or not rel:
        return ""
    p = Path(out_dir) / rel
    if not p.is_file():
        return ""
    try:
        import cv2
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        im = cv2.resize(im, (360, max(1, int(h * 360 / w))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 72])
        return f'<img class="snap" src="data:image/jpeg;base64,{base64.b64encode(buf.tobytes()).decode()}" alt="">' if ok else ""
    except Exception:
        return ""


def _iso_min(t) -> str:
    if not t:
        return "–"
    if isinstance(t, str):
        t = _dt(t)
    return t.strftime("%d %b %Y, %H:%M") if t else "–"


def report_html(res: Dict, cameras: Dict[str, Dict], logo_path: Optional[Path] = None,
                out_dir: Optional[Path] = None) -> str:
    s = scan_summary(res, cameras)
    e = html.escape
    tgt = s["target_name"]
    logo = ""
    if logo_path and logo_path.exists():
        logo = f'<img src="data:image/png;base64,{base64.b64encode(logo_path.read_bytes()).decode()}" alt="">'
    cam_label = res["camera"] if len(s["cameras"]) <= 1 else f'{len(s["cameras"])} cameras'

    def stat(n, label, cls=""):
        return f'<div class="stat {cls}"><b>{n}</b><span>{e(label)}</span></div>'

    other = "".join(stat(v, f"with {k.lower()}s") for k, v in s["other"].items())
    sight_rows = "".join(f"<tr><td>{e(k)}</td><td>{v}</td><td>{s['most_at_once'].get(k, '–')}</td></tr>"
                         for k, v in s["sightings"].items()) or '<tr><td colspan="3">None</td></tr>'
    rv = s["reviewed"]
    review_line = (f"You answered {rv.get('yes', 0)} Yes, {rv.get('no', 0)} No and {rv.get('unsure', 0)} Not sure."
                   if rv else "No answers given yet.")
    if s["to_review"]:
        review_line += f" {s['to_review']} still waiting in the review queue."

    cam_rows = "".join(
        f"<tr><td>{e(c['camera'])}</td><td>{c['files']}</td><td>{c['with_target']}</td><td>{c['sightings']}</td>"
        f"<td>{c['check']}</td><td>{_iso_min(c['first'])}</td><td>{_iso_min(c['last'])}</td>"
        f"<td>{'%.5f, %.5f' % (c['lat'], c['lon']) if c['lat'] is not None else 'not set'}</td></tr>"
        for c in s["cameras"])

    peak = max(s["by_hour"]) or 1
    hours = "".join(
        f'<div class="bar"><i style="height:{100 * n / peak:.0f}%"></i><em>{n or ""}</em><span>{h:02d}</span></div>'
        for h, n in enumerate(s["by_hour"]))
    day_rows = "".join(f"<tr><td>{datetime.fromisoformat(d['date']).strftime('%a %d %b %Y')}</td>"
                       f"<td>{d['files']}</td><td>{d['with_target']}</td></tr>" for d in s["by_day"])

    recs = detection_records(res, cameras)
    rejected = sum(1 for f in res["files"] for x in f["sightings"]
                   if x.get("review") == "no" and x["name"].lower() not in PEOPLE)
    rec_rows = []
    for r in recs:
        when = r["at"].strftime("%d %b %Y") if r["at"] else "–"
        clock = r["at"].strftime("%H:%M:%S") if r["at"] else "–"
        place = f"{r['lat']:.5f}, {r['lon']:.5f}" if r["lat"] is not None and r["lon"] is not None else ""
        clip = "photo" if r["kind"] == "photo" else (
            f"{_clock(r['start'])} to {_clock(r['end'])}" if r["seen_s"] else f"at {_clock(r['start'])} (1 frame)")
        rec_rows.append(
            f'<tr class="{"" if r["counted"] else "unsure"}"><td>{r["record"]}</td><td>{when}<br>{clock}'
            f'{" · night" if r["night"] else ""}</td><td>{e(r["camera"])}<br><small>{e(place)}</small></td>'
            f'<td>{e(r["animal"])}<br><small>{r["in_file"]} at once in this file</small></td>'
            f'<td>{e(r["file"])}<br><small>{e(clip)}</small></td><td>{round(100 * r["confidence"])}%</td>'
            f'<td>{e(r["status"])}</td><td>{_thumb(out_dir, r["snapshot"])}</td></tr>')
    rec_note = (f"{len(recs)} records, in time order. Rows in grey still need checking. "
                + (f"{rejected} detection{'s' if rejected != 1 else ''} you answered No to "
                   f"{'are' if rejected != 1 else 'is'} left out. " if rejected else "")
                + "Times are the recording time plus when the animal appears in the clip.")

    problems = [f for f in res["files"] if f["status"] == "error" or f.get("warning")]
    problem_rows = "".join(
        f"<tr><td>{e(f['name'])}</td><td>{e(f['camera'])}</td><td>{_iso_min(f.get('datetime'))}</td>"
        f"<td>{'Not checked: ' + e(f.get('error') or 'could not be opened') if f['status'] == 'error' else 'Partly checked: ' + e(f['warning'])}</td></tr>"
        for f in sorted(problems, key=lambda f: f["name"]))
    problems_html = (f'<h2>Files that couldn\'t be fully checked</h2><p class="muted">Worth opening these yourself. '
                     f'Partly checked files keep any sightings found in the part that could be read.</p>'
                     f'<table><tr><th>File</th><th>Camera</th><th>Recorded</th><th>What happened</th></tr>{problem_rows}</table>'
                     if problems else "")
    timing_note = ""
    if s["times_from_camera"] < s["files"]:
        timing_note = (f'<p class="muted">{s["files"] - s["times_from_camera"]} of {s["files"]} files had no recording '
                       f'time inside them, so their file date is used. That date changes when files are copied, '
                       f'so treat their dates and hours with care.</p>')

    when = _iso_min(s["started"])
    status = {"done": "Finished", "cancelled": "Stopped early", "running": "Still running"}.get(s["status"], s["status"])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Squirrel Scanner report – {e(cam_label)} – {e(when)}</title>
<style>
  @page {{ size: A4; margin: 16mm 14mm; }}
  body {{ font: 14px/1.5 "Segoe UI", system-ui, sans-serif; color: #241a1c; margin: 0 auto; max-width: 960px; padding: 24px; }}
  header {{ display: flex; align-items: center; gap: 16px; border-bottom: 3px solid #4a1520; padding-bottom: 12px; }}
  header img {{ width: 56px; height: 56px; border-radius: 12px; }}
  h1 {{ font-size: 24px; margin: 0; }} h2 {{ font-size: 17px; margin: 28px 0 8px; color: #4a1520; }}
  .muted {{ color: #6b5d60; }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-top: 16px; }}
  .stat {{ border: 1px solid #e4d9d6; border-radius: 10px; padding: 10px 14px; }}
  .stat b {{ display: block; font-size: 26px; }} .stat.t b {{ color: #8e2433; }} .stat.c b {{ color: #a86a00; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ text-align: left; padding: 5px 8px; border-bottom: 1px solid #eee5e2; vertical-align: top; }}
  th {{ background: #f6efec; }}
  .hours {{ display: grid; grid-template-columns: repeat(24, 1fr); gap: 3px; height: 140px; align-items: end; margin-top: 8px; }}
  .bar {{ display: flex; flex-direction: column; justify-content: flex-end; height: 100%; text-align: center; font-size: 10px; }}
  .bar i {{ display: block; background: #8e2433; border-radius: 3px 3px 0 0; min-height: 1px; }}
  .bar em {{ font-style: normal; order: -1; }} .bar span {{ color: #6b5d60; }}
  dl {{ display: grid; grid-template-columns: max-content 1fr; gap: 2px 16px; margin: 0; }} dt {{ color: #6b5d60; }} dd {{ margin: 0; }}
  .recs td {{ font-size: 12.5px; }} .recs small {{ color: #6b5d60; }} tr.unsure td {{ color: #8a7d80; }}
  .snap {{ width: 190px; border-radius: 6px; display: block; }}
  .print {{ float: right; }} @media print {{ .print {{ display: none; }} h2 {{ break-after: avoid; }} tr {{ break-inside: avoid; }} }}
</style></head><body>
<button class="print" onclick="window.print()">Print / save as PDF</button>
<header>{logo}<div><h1>Squirrel Scanner report</h1>
<div class="muted">{e(cam_label)} · scanned {e(when)} · {e(status)}</div></div></header>

<div class="stats">
  {stat(s["files"], "files checked")}
  {stat(s["with_target"], f"with {tgt.lower()}s", "t")}
  {other}
  {stat(s["check"], "need a look", "c")}
  {stat(s["empty"], "empty")}
  {stat(s["errors"], "couldn't open") if s["errors"] else ""}
</div>

<h2>Sightings</h2>
<table><tr><th>Animal</th><th>Sightings</th><th>Most at once</th></tr>{sight_rows}</table>
<p>{e(review_line)} A sighting is one animal's visit in a video (or one animal in a photo); counts follow your answers.</p>
<dl>
  <dt>First {e(tgt.lower())}</dt><dd>{_iso_min(s["first_seen"])}</dd>
  <dt>Last {e(tgt.lower())}</dt><dd>{_iso_min(s["last_seen"])}</dd>
  <dt>Day / night</dt><dd>{s["day_files"]} {e(tgt.lower())} files by day, {s["night_files"]} at night (infrared)</dd>
  <dt>Footage covers</dt><dd>{_iso_min(s["recorded_from"])} to {_iso_min(s["recorded_to"])}</dd>
</dl>

<h2>Cameras</h2>
<table><tr><th>Camera</th><th>Files</th><th>With {e(tgt.lower())}s</th><th>Sightings</th><th>Need a look</th><th>First seen</th><th>Last seen</th><th>Location</th></tr>{cam_rows}</table>

<h2>{e(tgt)}s by time of day</h2>
<p class="muted">Files with a {e(tgt.lower())}, by the hour they were recorded.</p>
<div class="hours">{hours}</div>
{timing_note}

<h2>By day</h2>
<table><tr><th>Date</th><th>Files</th><th>With {e(tgt.lower())}s</th></tr>{day_rows}</table>

<h2>Detection records</h2>
<p class="muted">{e(rec_note)}</p>
<table class="recs"><tr><th>No.</th><th>Date and time</th><th>Camera</th><th>Animal</th><th>File / in clip</th><th>Sure</th><th>Status</th><th>Snapshot</th></tr>{"".join(rec_rows) or '<tr><td colspan="8">No detections</td></tr>'}</table>

{problems_html}

<h2>About this scan</h2>
<dl>
  <dt>Folder</dt><dd>{e(s["folder"] or "uploaded files")}</dd>
  <dt>Files</dt><dd>{s["videos"]} videos ({duration_text(s["video_seconds"])} of footage), {s["photos"]} photos</dd>
  <dt>Started</dt><dd>{_iso_min(s["started"])}</dd>
  <dt>Finished</dt><dd>{_iso_min(s["finished"])}</dd>
  <dt>Took</dt><dd>{duration_text(s["wall_seconds"])}{f' ({duration_text(s["active_seconds"])} scanning, about {s["per_file_seconds"]} s per file)' if s["active_seconds"] else ""}</dd>
  <dt>Scan type</dt><dd>{e(str(s["mode"]))} · {e(str(s["level"]))}</dd>
  <dt>Model</dt><dd>{e(str(s["model"]))}{f' (made {e(s["model_date"])})' if s["model_date"] else ""}</dd>
</dl>
<p class="muted">Made by Squirrel Scanner. Results come from an AI model and your review answers; unreviewed results may contain mistakes.</p>
</body></html>"""
