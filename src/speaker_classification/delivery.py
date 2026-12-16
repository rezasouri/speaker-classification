"""Per-run customer exports for the cluster command."""

import json
import shutil
from datetime import datetime
from html import escape
from pathlib import Path
from tempfile import mkdtemp

from tqdm import tqdm


def create_run(base: Path) -> Path:
    base = base.expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=datetime.now().strftime("run-%Y%m%d-%H%M%S-"), dir=base))
    (run / ".speaker-run").touch()
    return run


def export_audio(rows, run: Path, progress: bool):
    (run / "UNKNOWN").mkdir()
    paths = []
    errors = []
    for row in tqdm(
        rows.itertuples(),
        total=len(rows),
        desc="Copying recordings",
        unit="file",
        disable=not progress,
    ):
        source = Path(row.audio_path)
        folder = run / row.predicted_speaker_id
        target = folder / source.name
        temporary = folder / f".{row.audio_id}.partial"
        try:
            folder.mkdir(exist_ok=True)
            if target.exists():
                target = folder / f"{row.audio_id}{source.suffix}"
                while target.exists():
                    target = folder / f"_{target.name}"
            shutil.copyfile(source, temporary)
            temporary.replace(target)
            paths.append(str(target.relative_to(run)))
            errors.append("")
        except OSError as error:
            temporary.unlink(missing_ok=True)
            paths.append("")
            errors.append(str(error))
    rows["export_path"] = paths
    rows["copy_error"] = errors


def write_report(run, summary, groups):
    statuses = summary["statuses"]
    count = summary["recordings"]
    accepted = statuses.get("ACCEPTED", 0)
    cards = "".join(
        f"<div>{label}<strong>{value:,}</strong></div>"
        for label, value in [
            ("کل فایل‌ها", count),
            ("گوینده‌ها", summary["clusters"]),
            ("پذیرفته‌شده", accepted),
            ("بدون انتساب", count - accepted),
        ]
    )
    items = "".join(
        f'<tr><td><a href="{key}/">{key}</a></td><td>{row.recordings:,}</td>'
        f"<td>{row.duration / 60:,.1f}</td><td>{row.mean_confidence:.3f}</td></tr>"
        for key, row in groups.sort_values("recordings", ascending=False).iterrows()
    )
    reasons = {
        "INVALID_AUDIO": "خطای خواندن صوت",
        "INSUFFICIENT_SPEECH": "گفتار ناکافی",
        "MISSING_VECTOR": "بردار ناقص",
        "UNCERTAIN": "اطمینان ناکافی",
        "OUTLIER": "خارج از خوشه",
        "INFERENCE_FAILED": "خطای استخراج بردار",
    }
    rejected = " · ".join(
        f"{escape(reasons.get(key, key))} ({value:,})"
        for key, value in statuses.items()
        if key != "ACCEPTED"
    )
    models = escape(" + ".join(summary["models"]))
    warning = ""
    if summary["copy_errors"]:
        warning = (
            f"<p>خطای کپی در {summary['copy_errors']} فایل. ستون copy_error را بررسی کنید.</p>"
        )
    html = f"""<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>گزارش خوشه‌بندی صدا</title>
<style>
body{{margin:4vw auto;max-width:950px;padding:0 16px;background:#f4f6fa;color:#17283c;font:16px/1.9 Tahoma,sans-serif}}
section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px}}
div,table{{background:white;border-radius:12px;padding:16px}}strong{{display:block;font: bold 28px/1.6 sans-serif}}
a{{color:#006c67}}table{{width:100%;text-align:right;border-spacing:0}}td,th{{border-bottom:1px solid #dde4ee;padding:7px}}
</style><h1>گزارش خوشه‌بندی صدا</h1>
<p><bdi>{models}</bdi> · زمان اجرا {summary["seconds"]:,.1f} ثانیه</p>
<section>{cards}</section><p>{warning}</p>
<a href="speaker_labels.csv">فهرست کامل فایل‌ها</a> ·
<a href="uncertain_samples.csv">دلایل عدم انتساب</a> · <a href="UNKNOWN/">پوشهٔ بدون انتساب</a>
<p>{rejected}</p><h2>پوشه‌های گویندگان</h2>
<table><thead><tr><th>شناسه</th><th>تعداد</th><th>مدت (دقیقه)</th><th>میانگین امتیاز</th></tr></thead>
<tbody>{items}</tbody></table><p>امتیاز، احتمال آماری صحت تشخیص نیست.</p></html>"""
    (run / "report.html").write_text(html, encoding="utf-8")


def record_failure(run, error):
    detail = {"status": "FAILED", "type": type(error).__name__, "message": str(error)}
    (run / "error.json").write_text(json.dumps(detail, ensure_ascii=False, indent=2))
