"""Publish the exact native50 candidates and their frozen hand-region decisions."""

import argparse
import hashlib
import html
import json
import shutil
from pathlib import Path

import av


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    study = a.root / "artifacts/hand-detail"
    curation = json.loads((study / "curation.json").read_text())
    assert curation["status"] == "curated-before-training"
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "media").mkdir()
    cards, rows = [], []
    for row in sorted(curation["candidates"], key=lambda row: row["index"]):
        index = row["index"]
        source = study / row["preview"]
        assert digest(source) == row["preview_sha256"]
        sample = study / row["sample"]
        assert digest(sample) == row["sample_sha256"]
        teacher = json.loads(sample.with_suffix(".json").read_text())
        assert teacher["arm"] == "native50" and teacher["steps"] == teacher["executed_steps"] == 50
        assert teacher["seed"] == 6100 + index
        filename = f"media/teacher-{index}-{row['preview_sha256'][:12]}.mp4"
        poster = filename + ".jpg"
        shutil.copyfile(source, a.output / filename)
        with av.open(str(source)) as container:
            frame = next(container.decode(video=0))
            assert (frame.width, frame.height) == (1344, 768)
            frame.to_image().resize((672, 384)).save(a.output / poster, quality=92)
        decision = "Accepted regions" if row["accepted"] else "Rejected"
        split = "Training" if row["split"] == "training" else "Validation only"
        buttons = "".join(
            f'<button data-frame="{region["frames"][0]}">Frames {region["frames"][0]}–{region["frames"][1] - 1}</button>'
            for region in row["regions"]
        )
        inspection_links = []
        used = {region["inspection"]: region for region in row["regions"] if "inspection" in region}
        excluded = {region["inspection"] for region in row.get("discarded_detail_regions", [])}
        for relative, sha in row["inspection_sha256"].items():
            source_image = study / relative
            assert digest(source_image) == sha
            target_image = a.output / relative
            target_image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_image, target_image)
            label = "Context sheet"
            if relative in used:
                first, last = used[relative]["frames"]
                label = f"Used crop, approved frames {first}–{last - 1}"
            elif relative in excluded:
                label = "Excluded crop"
            inspection_links.append(
                f'<a href="{html.escape(relative, quote=True)}">{html.escape(label)} · '
                f"{html.escape(Path(relative).name)}</a>"
            )
        regions = html.escape(json.dumps(row["regions"]), quote=True)
        cards.append(
            f'<section data-regions="{regions}"><h2>Candidate {index} · {split} · seed {teacher["seed"]}</h2>'
            f'<p><strong>{decision}.</strong> {html.escape(row["observations"])}</p>'
            f'<div class="player"><video controls playsinline preload="none" poster="{poster}" src="{filename}"></video>'
            '<canvas width="1344" height="768"></canvas></div>'
            f'<div class="buttons">{buttons}<button data-step="-1">Previous frame</button>'
            '<button data-step="1">Next frame</button><span class="time"></span></div>'
            f'<details><summary>Prompt and inspection</summary><p>{html.escape(teacher["prompt"])}</p>'
            f'<p>{html.escape(row["overview"])}</p><p>{" · ".join(inspection_links)}</p>'
            f'<pre>{html.escape(json.dumps(row["regions"], indent=2))}</pre></details>'
            "</section>"
        )
        rows.append(dict(row, file=filename, prompt=teacher["prompt"], seed=teacher["seed"]))
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Curated hand-detail teachers</title><style>
body{background:#101724;color:#edf2fc;font:16px/1.5 system-ui;margin:0}main{max-width:1500px;margin:auto;padding:28px}p{color:#bbc9dd}a{color:#9ec7ff}.grid{display:grid;grid-template-columns:1fr 1fr;gap:24px}section{min-width:0}video{width:100%;display:block;background:black}.player{position:relative}canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}button{background:#223550;color:white;border:1px solid #577294;border-radius:4px;padding:6px;cursor:pointer}.buttons{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}h2{font-size:20px}pre{overflow:auto}@media(max-width:800px){.grid{grid-template-columns:1fr}}
</style><main><h1>Curated native50 hand-detail teachers</h1>
<p>Twelve new native BF16 50-step candidates. Green boxes mark approved regions only while their accepted frame ranges are active. Frame numbering starts at zero, at 24 fps.</p>
<p>Teacher curation was frozen before training. Only accepted training scenes supply gradients; validation scenes select checkpoints. Generated hands are not guaranteed ground truth, and these decisions do not certify audio or exact object manipulation.</p>
<p>The loss uses native decoded float tensors, not these compressed previews. Full curation and hashes: <a href="curation.json">curation.json</a>.</p><div class="grid">"""
    page += "".join(cards) + """</div><script>
const sections=[...document.querySelectorAll('section')];
for(const s of sections){const v=s.querySelector('video'),c=s.querySelector('canvas'),ctx=c.getContext('2d'),regions=JSON.parse(s.dataset.regions);
 const draw=()=>{const f=Math.floor(v.currentTime*24+0.01);ctx.clearRect(0,0,c.width,c.height);ctx.strokeStyle='#5dff9c';ctx.lineWidth=4;for(const r of regions)if(f>=r.frames[0]&&f<r.frames[1]){const [x0,y0,x1,y1]=r.box;ctx.strokeRect(x0,y0,x1-x0,y1-y0)}s.querySelector('.time').textContent='Frame '+f;};
 v.addEventListener('play',()=>sections.forEach(other=>{const ov=other.querySelector('video');if(ov!==v)ov.pause()}));
 for(const name of ['timeupdate','seeked','loadedmetadata','pause'])v.addEventListener(name,draw);
 if(v.requestVideoFrameCallback){const next=()=>{draw();v.requestVideoFrameCallback(next)};v.requestVideoFrameCallback(next)}
 for(const b of s.querySelectorAll('button'))b.addEventListener('click',()=>{v.pause();const frame=b.dataset.frame!==undefined?Number(b.dataset.frame):Math.floor(v.currentTime*24+0.01)+Number(b.dataset.step);v.currentTime=Math.max(0,Math.min(123,frame))/24;draw()});draw();
}
</script></main></html>"""
    (a.output / "index.html").write_text(page)
    (a.output / "curation.json").write_text(json.dumps(curation, indent=2) + "\n")
    (a.output / "manifest.json").write_text(json.dumps(dict(clips=rows), indent=2) + "\n")
    print(json.dumps(dict(teacher_clips=len(rows), output=str(a.output))))


if __name__ == "__main__":
    main()
