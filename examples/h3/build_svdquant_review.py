"""Assemble matched denoiser-quality controls and practical pipeline clips."""

import argparse
import hashlib
import html
import json
import shutil
from pathlib import Path

import av
from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", required=True)
    p.add_argument("--previous", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    root, old, output = map(Path, (args.artifacts, args.previous, args.output))
    output.mkdir(parents=True, exist_ok=False)
    (output / "media").mkdir()
    groups = []

    def add(title, note, clips, metrics=()):
        groups.append(
            dict(
                title=title,
                note=note,
                clips=[dict(label=a, source=str(b)) for a, b in clips],
                metrics=[dict(file=str(f), values=json.loads(f.read_text())) for f in metrics],
            )
        )

    for index, title in ((3, "Violin and hand motion"), (4, "Dialogue and pocket watch")):
        add(
            "Denoiser precision · " + title,
            "Same conditioning, seed, eight PDD steps, dense BF16 attention, full-precision layer transfers and FP16 video decoder. "
            "Only denoiser precision/calibration changes. These are quality controls, not fast-pipeline latency measurements.",
            [
                ("BF16 denoiser", old / f"quality-ablation/bf16-decoder-fp16-p{index}/video.mp4"),
                ("Original FP4", old / f"quality-ablation/fp4-decoder-fp16-p{index}/video.mp4"),
                ("Correction refit", root / f"quality-refit/fp4-decoder-fp16-p{index}/video.mp4"),
                ("Correction + scale refit", root / f"quality-best/fp4-decoder-fp16-p{index}/video.mp4"),
            ],
            [
                old / f"quality-ablation/denoiser-p{index}.json",
                root / f"quality-refit/denoiser-p{index}.json",
                root / f"quality-best/denoiser-p{index}.json",
            ],
        )
    for index, title in enumerate(("Fast footwork", "Explicit speech", "Guitar fingering", "Ball impacts")):
        add(
            "Broader denoiser control · " + title,
            "Fresh matched BF16 and FP4 denoiser runs. Same dense attention, FP16 decoder, full-precision layer transfers, "
            "seed and eight-step PDD model. These prompts were excluded from calibration and layer selection.",
            [
                ("BF16 denoiser", root / f"broad-bf16/bf16-decoder-fp16-p{index}/video.mp4"),
                ("Original FP4", root / f"broad-fp4/fp4-decoder-fp16-p{index}/video.mp4"),
                ("Correction refit", root / f"broad-refit/fp4-decoder-fp16-p{index}/video.mp4"),
                ("Correction + scale refit", root / f"broad-best/fp4-decoder-fp16-p{index}/video.mp4"),
            ],
            [root / f"{arm}/denoiser-p{index}.json" for arm in ("broad-fp4", "broad-refit", "broad-best")],
        )
    for repeat, title in ((1, "Violin"), (4, "Dialogue")):
        for mode, arms in (
            ("Sol6 / VC2", ("control-refresh", "refit-hybrid", "best-hybrid")),
            ("VC for all eight steps", ("vc-before", "refit-vc", "best-vc")),
        ):
            add(
                f"Practical pipeline · {title} · {mode}",
                "Same attention schedule, FP4 decoder, INT8 peer transport and eight steps. All use native SwiGLU/return fusion "
                "and GPU video export. Compare the stored denoiser calibrations with the actual serving path.",
                [
                    (label, root / arm / f"pipeline-{repeat}.mp4")
                    for label, arm in zip(
                        ("Original FP4", "Correction refit", "Correction + scale refit"), arms, strict=True
                    )
                ],
            )
    for count in (1, 2):
        add(
            f"Preserved reference routes · {count} input" + ("s" if count > 1 else ""),
            "Prior functional-acceptance clips, included for reference. These checkpoints are unchanged by the T2VA calibration: "
            "dedicated Ref2VA uses 50 steps; VDN Ref2VA-like uses eight DMD evaluations. They are separate capacity-sharded routes.",
            [
                ("Dedicated Ref2VA · unchanged", old / f"dedicated-reference/refs-{count}.mp4"),
                ("VDN Ref2VA-like · unchanged", old / f"vdn-reference-v5/refs-{count}.mp4"),
            ],
        )
        fixture = json.loads((old / f"reference-fixtures/refs-{count}.json").read_text())
        groups[-1]["reference_inputs"] = fixture["inputs"]

    seen = {}
    for number, group in enumerate(groups):
        for item in group.get("reference_inputs", []):
            source = Path(item["path"])
            if hashlib.sha256(source.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Reference image changed: {source}")
            item["file"] = f"media/reference-{item['sha256'][:16]}{source.suffix}"
            shutil.copyfile(source, output / item["file"])
        sheets = []
        for clip in group["clips"]:
            source = Path(clip["source"])
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest not in seen:
                destination = f"media/{len(seen):02d}-{source.parent.name}-{source.name}"
                shutil.copyfile(source, output / destination)
                seen[digest] = destination
            clip.update(file=seen[digest], sha256=digest)
            column = Image.new("RGB", (336, 1320), "#172033")
            draw = ImageDraw.Draw(column)
            draw.text((8, 8), clip["label"], fill="white")
            count = 0
            with av.open(str(source)) as container:
                for i, frame in enumerate(container.decode(video=0)):
                    if i not in (0, 24, 48, 72, 96, 120):
                        continue
                    picture = frame.to_image().resize((336, 192))
                    column.paste(picture, (0, 32 + count * 214))
                    draw.text((8, 32 + count * 214 + 194), f"{i / 24:.1f} s", fill="white")
                    if i == 0:
                        clip["poster"] = clip["file"] + ".jpg"
                        picture.save(output / clip["poster"], quality=92)
                    count += 1
            if count != 6:
                raise ValueError(f"Missing comparison frames: {source}")
            sheets.append(column)
        sheet = Image.new("RGB", (336 * len(sheets), 1320), "#172033")
        for i, column in enumerate(sheets):
            sheet.paste(column, (336 * i, 0))
        group["contact_sheet"] = f"frames-{number:02d}.jpg"
        sheet.save(output / group["contact_sheet"], quality=94)

    esc = html.escape
    sections = []
    for i, group in enumerate(groups):
        inputs = "".join(
            f'<figure><img style="max-height:180px" alt="Reference input {j + 1}" src="{esc(item["file"])}">'
            f"<figcaption>Reference {j + 1}</figcaption></figure>"
            for j, item in enumerate(group.get("reference_inputs", []))
        )
        cards = "".join(
            f'<article><h3>{esc(c["label"])}</h3><div class="viewport"><video preload="none" controls playsinline '
            f'poster="{esc(c["poster"])}" src="{esc(c["file"])}"></video></div><a href="{esc(c["file"])}">Original clip</a></article>'
            for c in group["clips"]
        )
        options = "".join(f'<option value="{j}">{esc(c["label"])}</option>' for j, c in enumerate(group["clips"]))
        measurements = ""
        if group["metrics"]:
            rows = []
            for clip, metric in zip(group["clips"][1:], group["metrics"], strict=True):
                m = metric["values"]
                rows.append(
                    f'<tr><td>{esc(clip["label"])}</td><td>{m["video_psnr_db"]:.2f}</td>'
                    f'<td>{m["video_ssim_mean"]:.3f}</td><td>{m["audio_relative_rmse"]:.3f}</td></tr>'
                )
            measurements = (
                "<details><summary>Similarity to BF16 — not quality ratings</summary><p>Composition and audio-phase changes can dominate these distances.</p><table><thead><tr><th>Calibration</th><th>Video PSNR (dB)</th><th>Video SSIM</th><th>Audio relative RMSE</th></tr></thead><tbody>"
                + "".join(rows)
                + "</tbody></table></details>"
            )
        sections.append(
            f'<section id="g{i}"><h2>{esc(group["title"])}</h2><p>{esc(group["note"])}</p>'
            f'<div class="bar">{inputs}</div>'
            f'<div class="bar"><button class="play">Play together</button><button class="pause">Pause</button>'
            f'<button class="start">Start</button><label>Soundtrack <select class="audio">{options}</select></label>'
            '<label>Zoom <select class="zoom"><option value="1">Full frame</option><option value="2">2×</option><option value="3">3×</option></select></label>'
            '<label>Left / right <input class="x" type="range" value="50"></label><label>Up / down <input class="y" type="range" value="50"></label></div>'
            '<div class="bar"><label>Matched frame <input class="seek" type="range" min="0" max="123" step="1" value="0"></label><span class="position">0.00 s</span><span class="status"></span></div>'
            f'<div class="clips" style="--columns:{len(group["clips"])}">{cards}</div>{measurements}'
            f'<details><summary>Six matched moments</summary><img alt="Frames from zero through five seconds" src="{group["contact_sheet"]}"></details></section>'
        )
    nav = "".join(f'<a href="#g{i}">{esc(g["title"])}</a>' for i, g in enumerate(groups))
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 denoiser quality review</title><style>
body{margin:0;background:#101724;color:#edf2fc;font:16px/1.5 system-ui,sans-serif}main{max-width:1800px;margin:auto;padding:30px}
h1{font-size:36px}h2{font-size:24px}h3{font-size:15px;min-height:2.8em}p{max-width:1200px;color:#bac8dc}a{color:#91beff}
nav,.bar{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:18px 0}nav a{font-size:13px;background:#243149;padding:5px 8px;border-radius:5px}
section{padding:24px 0;border-top:1px solid #3a4960}.clips{display:grid;grid-template-columns:repeat(var(--columns),minmax(0,1fr));gap:14px}
.viewport{overflow:hidden;background:black;aspect-ratio:1.75}video{width:100%;height:100%;object-fit:contain}button,select{padding:7px;background:#263954;color:white;border:1px solid #65748b;border-radius:5px}
label{font-size:13px}.status{color:#ffc79b;font-size:13px}details{margin-top:20px}summary{cursor:pointer}img{max-width:100%}table{border-collapse:collapse}td,th{padding:8px 16px;text-align:left;border-bottom:1px solid #38455c}
@media(max-width:1000px){.clips{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:600px){main{padding:14px}.clips{grid-template-columns:1fr}}
</style><main><h1>H3 denoiser quality review</h1><p>Matched original FP4, correction refit, and correction plus channel-scale refit. All T2VA clips retain eight PDD steps, 1344 × 768 and 124 frames with stereo audio. The BF16 denoiser control uses that same distilled model; it is not an undistilled, full-step quality ceiling. Calibration-only selection does not establish perceptual superiority. Choose one soundtrack at a time; pause and use the matched-frame slider for detail.</p>
"""
    report = root / "results.json"
    if report.exists():
        results = json.loads(report.read_text())
        shutil.copyfile(report, output / "results.json")
        labels = (
            ("Original FP4", "control-refresh", "vc-before"),
            ("Correction refit", "refit-hybrid", "refit-vc"),
            ("Correction + scale refit", "best-hybrid", "best-vc"),
        )
        rows = "".join(
            f'<tr><td>{esc(label)}</td><td>{results["latency"][hybrid]["warm_median_mp4"]:.3f} s</td>'
            f'<td>{results["latency"][vc]["warm_median_mp4"]:.3f} s</td></tr>'
            for label, hybrid, vc in labels
        )
        page += (
            "<table><thead><tr><th>Denoiser</th><th>Sol6 / VC2</th><th>All eight VC</th></tr></thead><tbody>"
            + rows
            + '</tbody></table><p>Warm complete-MP4 medians on eight RTX 5090s, four retained requests per arm. Includes fresh text encoding and video/audio export; startup is excluded. <a href="results.json">Measurements and provenance</a>.</p>'
        )
    page += "<nav>" + nav + "</nav>" + "".join(sections)
    page += """<script>
const groups=[...document.querySelectorAll('section')];
for(const s of groups){const vs=[...s.querySelectorAll('video')],seek=s.querySelector('.seek'),status=s.querySelector('.status');
const listen=()=>vs.forEach((v,i)=>v.muted=i!==Number(s.querySelector('.audio').value));listen();s.querySelector('.audio').onchange=listen;
const ready=v=>v.readyState>=1?Promise.resolve():new Promise((resolve,reject)=>{v.addEventListener('loadedmetadata',resolve,{once:true});v.addEventListener('error',reject,{once:true});v.load();});
const setTime=async t=>{await Promise.all(vs.map(ready));vs.forEach(v=>v.currentTime=t);};
s.querySelector('.play').onclick=async()=>{status.textContent='';for(const g of groups)if(g!==s)g.querySelectorAll('video').forEach(v=>v.pause());try{await setTime(vs[0].ended?0:vs[0].currentTime);listen();await Promise.all(vs.map(v=>v.play()));}catch(e){status.textContent='Playback failed; use the original clip link.';}};
s.querySelector('.pause').onclick=()=>vs.forEach(v=>v.pause());s.querySelector('.start').onclick=()=>setTime(0).catch(()=>status.textContent='Could not load clip.');
seek.oninput=async()=>{vs.forEach(v=>v.pause());const t=Number(seek.value)/24;s.querySelector('.position').textContent=t.toFixed(2)+' s';try{await setTime(t);}catch(e){status.textContent='Could not seek clip.';}};
vs[0].addEventListener('timeupdate',()=>{if(!vs[0].paused){seek.value=Math.min(123,Math.round(vs[0].currentTime*24));s.querySelector('.position').textContent=vs[0].currentTime.toFixed(2)+' s';for(const v of vs.slice(1))if(Math.abs(v.currentTime-vs[0].currentTime)>.08)v.currentTime=vs[0].currentTime;}});
const zoom=()=>vs.forEach(v=>{v.style.transform=`scale(${s.querySelector('.zoom').value})`;v.style.transformOrigin=`${s.querySelector('.x').value}% ${s.querySelector('.y').value}%`;});
for(const c of ['.zoom','.x','.y'])s.querySelector(c).oninput=zoom;
}
</script></main></html>"""
    (output / "index.html").write_text(page)
    (output / "manifest.json").write_text(json.dumps(dict(groups=groups, unique_clips=len(seen)), indent=2))
    print(json.dumps(dict(groups=len(groups), unique_clips=len(seen), output=str(output))))


if __name__ == "__main__":
    main()
