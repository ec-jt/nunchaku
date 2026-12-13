"""Build an offline, synchronized video review from completed H3 evidence.

Playback files retain their own soundtrack. Contact sheets are previews only;
all numeric comparisons use raw tensors or original decoded streams.
"""

import argparse
import hashlib
import html
import json
import shutil
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw


def preview(clips, destination):
    """Labeled side-by-side preview; only the left source's audio is included."""
    with ExitStack() as stack:
        inputs = [stack.enter_context(av.open(c["source"])) for c in clips]
        output = stack.enter_context(av.open(str(destination), "w"))
        video = output.add_stream("libx264", rate=24)
        video.width, video.height, video.pix_fmt = 448 * len(clips), 288, "yuv420p"
        video.options = {"crf": "18", "preset": "fast"}
        sound = output.add_stream("aac", rate=32000)
        sound.layout = "stereo"
        for index, frames in enumerate(zip(*(c.decode(video=0) for c in inputs))):
            canvas = Image.new("RGB", (video.width, video.height), "#171d28")
            draw = ImageDraw.Draw(canvas)
            for col, (frame, clip) in enumerate(zip(frames, clips)):
                draw.text((448 * col + 8, 8), clip["label"], fill="white")
                canvas.paste(frame.to_image().resize((448, 256)), (448 * col, 32))
            frame = av.VideoFrame.from_ndarray(np.array(canvas), format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, 24)
            for packet in video.encode(frame):
                output.mux(packet)
        for packet in video.encode():
            output.mux(packet)
        source = stack.enter_context(av.open(clips[0]["source"]))
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=32000)
        position = 0
        for frame in source.decode(audio=0):
            for converted in resampler.resample(frame):
                converted.pts, converted.time_base = position, Fraction(1, 32000)
                position += converted.samples
                for packet in sound.encode(converted):
                    output.mux(packet)
        for converted in resampler.resample(None):
            converted.pts, converted.time_base = position, Fraction(1, 32000)
            position += converted.samples
            for packet in sound.encode(converted):
                output.mux(packet)
        for packet in sound.encode():
            output.mux(packet)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    root, output = Path(args.artifacts).resolve(), Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    media = output / "media"
    media.mkdir()
    groups = []

    def group(title, note, clips, metrics=()):
        groups.append(
            dict(
                title=title,
                note=note,
                clips=[dict(label=x, source=str(root / y)) for x, y in clips],
                metrics=[dict(file=x, values=json.loads((root / x).read_text())) for x in metrics],
            )
        )

    for index, name, repeat in ((3, "Violin and hand motion", 1), (4, "Face, speech and pocket watch", 4)):
        group(
            "Attention · " + name,
            "Only the attention schedule changes. All use the calibrated FP4 model and decoder, eight PDD evaluations, "
            "the same seed and INT8 peer transport. Dense attention is not a full-BF16 model.",
            [
                ("Selected: Sol6 / VC2", f"final-native-mlp-return/pipeline-{repeat}.mp4"),
                ("VC for all eight steps", f"vc-optimized-full/pipeline-{repeat}.mp4"),
                ("Dense BF16 attention", f"dense-attention/pipeline-{repeat}.mp4"),
            ],
        )
    for index, name in enumerate(("Fast footwork", "Explicit speech", "Guitar fingering", "Ball impacts")):
        repeat = index * 2 + 1
        group(
            "Broader attention test · " + name,
            "Matched eight-step runs with fixed FP4 weights, decoder, seed and INT8 transport. "
            "Inspect motion and listen to each soundtrack separately.",
            [
                ("Selected: Sol6 / VC2", f"broad-native/pipeline-{repeat}.mp4"),
                ("VC for all eight steps", f"broad-vc/pipeline-{repeat}.mp4"),
                ("Dense BF16 attention", f"broad-dense/pipeline-{repeat}.mp4"),
            ],
        )
    for index, name in ((3, "Violin"), (4, "Dialogue")):
        group(
            "Denoiser quantization · " + name,
            "BF16 versus calibrated W4A4 + rank-32 denoiser. Both use the same two-GPU layer placement, "
            "dense BF16 attention, full-precision layer transfers, PDD eight-step schedule and FP16 video decoder. "
            "This isolates the quantized denoiser path; it is not the fast SP7 latency benchmark.",
            [
                ("BF16 denoiser / FP16 decoder", f"quality-ablation/bf16-decoder-fp16-p{index}/video.mp4"),
                ("FP4 denoiser / FP16 decoder", f"quality-ablation/fp4-decoder-fp16-p{index}/video.mp4"),
            ],
            [f"quality-ablation/denoiser-p{index}.json"],
        )
        for precision in ("bf16", "fp4"):
            group(
                f"Decoder only · {name} · {precision.upper()} denoiser latents",
                "Identical saved video and audio latents. Only video-decoder linear precision changes. "
                "Audio decoding is unchanged. Metrics are raw pre-encoding similarity, not perceptual ratings.",
                [
                    ("FP16 video decoder", f"quality-ablation/{precision}-decoder-fp16-p{index}/video.mp4"),
                    ("Calibrated FP4 video decoder", f"quality-ablation/{precision}-decoder-fp4-p{index}/video.mp4"),
                ],
                [f"quality-ablation/decoder-{precision}-p{index}.json"],
            )
    for refs in (1, 2):
        group(
            f"Reference support · {refs} reference image" + ("s" if refs > 1 else ""),
            "Separate released checkpoints and schedules: dedicated Ref2VA is 50 steps; VDN Ref2VA-like is eight DMD "
            "evaluations. Same reference inputs and requested scene, but not a numerical or latency ablation.",
            [
                ("Dedicated Ref2VA · 50 steps", f"dedicated-reference/refs-{refs}.mp4"),
                ("VDN Ref2VA-like · 8 evaluations", f"vdn-reference-v5/refs-{refs}.mp4"),
            ],
        )
        inputs = json.loads((root / f"reference-fixtures/refs-{refs}.json").read_text())["inputs"]
        groups[-1]["references"] = []
        for item in inputs:
            source = Path(item["path"])
            if hashlib.sha256(source.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Reference image hash changed: {source}")
            destination = media / source.name
            shutil.copyfile(source, destination)
            groups[-1]["references"].append("media/" + source.name)
    group(
        "Rejected fusion · dialogue sensitivity",
        "The QKV fusion candidate is deterministic but changes the trajectory and repeats a word in this fixture. "
        "It is excluded from the selected preset. Native SwiGLU and return fusion alone preserve the control output.",
        [
            ("Selected, exact-output fusion", "final-native-mlp-return/pipeline-4.mp4"),
            ("Experimental QKV + other fusions", "combined-native-full/pipeline-4.mp4"),
        ],
    )

    copied = {}
    diagnostic = root / "ball-events-v2/motion-audio.png"
    if diagnostic.exists():
        shutil.copyfile(diagnostic, output / "motion-audio.png")
        groups[5]["diagnostic"] = "motion-audio.png"
    for number, g in enumerate(groups):
        sheets = []
        for c in g["clips"]:
            source = Path(c["source"])
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest not in copied:
                name = f"{len(copied):02d}-{source.parent.name}-{source.name}"
                shutil.copyfile(source, media / name)
                copied[digest] = "media/" + name
            c.update(file=copied[digest], sha256=digest)
            frames = {}
            with av.open(str(source)) as container:
                for i, f in enumerate(container.decode(video=0)):
                    if i in (0, 24, 48, 72, 96, 120):
                        frames[i] = f.to_image().resize((336, 192))
            if len(frames) != 6:
                raise ValueError(f"Missing review frames: {source}")
            column = Image.new("RGB", (336, 6 * 214 + 36), "#171d28")
            draw = ImageDraw.Draw(column)
            draw.text((8, 10), c["label"], fill="white")
            for row, (i, f) in enumerate(frames.items()):
                y = 36 + row * 214
                column.paste(f, (0, y))
                draw.text((8, y + 194), f"{i / 24:.1f} s", fill="white")
            sheets.append(column)
        sheet = Image.new("RGB", (336 * len(sheets), sheets[0].height), "#171d28")
        for i, col in enumerate(sheets):
            sheet.paste(col, (i * 336, 0))
        g["contact_sheet"] = f"comparison-{number:02d}.jpg"
        sheet.save(output / g["contact_sheet"], quality=94)
        if number in (0, 6):
            g["preview"] = f"comparison-{number:02d}.mp4"
            g["preview_audio"] = "Left source only; use individual clips for soundtrack comparison."
            preview(g["clips"], output / g["preview"])

    esc = html.escape
    sections = []
    for i, g in enumerate(groups):
        cards = "".join(
            f'<article><h3>{esc(c["label"])}</h3><div class="viewport"><video preload="metadata" '
            f'playsinline controls src="{esc(c["file"])}"></video></div><p><a href="{esc(c["file"])}">'
            f"Open original clip</a></p></article>"
            for c in g["clips"]
        )
        options = "".join(f'<option value="{j}">{esc(c["label"])}</option>' for j, c in enumerate(g["clips"]))
        metrics = "".join(
            f'<details><summary>Raw similarity measurements: {esc(m["file"].split("/")[-1])}</summary>'
            + (
                "<p>Audio is exactly equal. The very large finite SNR below comes from the metric routine’s "
                "numerical floor; it is not a measured dynamic range.</p>"
                if m["values"]["audio_relative_rmse"] == 0
                else ""
            )
            + f'<pre>{esc(json.dumps(m["values"], indent=2))}</pre></details>'
            for m in g["metrics"]
        )
        refs = "".join(
            f'<img alt="Input reference" style="max-height:240px;width:auto;margin:8px" src="{esc(path)}">'
            for path in g.get("references", [])
        )
        diagnostic_view = (
            "<details><summary>Ball trajectory and audio-energy diagnostic</summary>"
            "<p>Color tracking can miss the ball. Audio peaks are not automatically identified as impacts; "
            'this is a timing aid, not an accuracy score.</p><img alt="Motion and audio-energy curves" '
            f'src="{esc(g["diagnostic"])}"></details>'
            if g.get("diagnostic")
            else ""
        )
        sections.append(
            f'<section id="g{i}"><h2>{esc(g["title"])}</h2><p>{esc(g["note"])}</p>'
            + refs
            + f'<div class="bar"><button class="play">Play together</button><button class="pause">Pause</button>'
            f'<button class="restart">Restart</button><label>Listen to <select class="audio">{options}</select></label>'
            '<label>Detail <select class="zoom"><option value="1">Full frame</option>'
            '<option value="2">2×</option><option value="3">3×</option></select></label>'
            '<label>Horizontal focus <input class="x" type="range" min="0" max="100" value="50"></label>'
            '<label>Vertical focus <input class="y" type="range" min="0" max="100" value="50"></label></div>'
            f'<div class="clips" style="--columns:{len(g["clips"])}">{cards}</div>{metrics}{diagnostic_view}'
            f'<details><summary>Six matched moments</summary><img alt="Frames at zero through five seconds" '
            f'src="{g["contact_sheet"]}"></details></section>'
        )
    nav = "".join(f'<a href="#g{i}">{esc(g["title"])}</a>' for i, g in enumerate(groups))
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 quality review</title><style>
body{margin:0;background:#0e1420;color:#e8edf6;font:16px/1.55 system-ui,sans-serif}main{max-width:1600px;margin:auto;padding:32px}
h1{font-size:36px;margin-bottom:8px}h2{font-size:25px}h3{font-size:16px;min-height:2.8em}p{max-width:1150px;color:#bdc9dd}
a{color:#8bbcff}nav{display:flex;gap:8px;flex-wrap:wrap;margin:25px 0}nav a{padding:5px 10px;background:#1e293c;border-radius:6px;font-size:13px}
section{padding:26px 0;border-top:1px solid #34425b;scroll-margin-top:20px}.bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
button,select{padding:7px;background:#23334d;color:white;border:1px solid #53637e;border-radius:5px}label{font-size:13px}
.clips{display:grid;grid-template-columns:repeat(var(--columns),minmax(0,1fr));gap:16px}.viewport{overflow:hidden;background:black;aspect-ratio:1.75}
video{width:100%;height:100%;object-fit:contain}img{max-width:100%;height:auto}pre{overflow:auto;background:#172133;padding:18px;font-size:13px}
details{margin:15px 0}summary{cursor:pointer}@media(max-width:800px){main{padding:16px}.clips{grid-template-columns:1fr}}
</style><main><h1>H3 quality review</h1><p>All primary comparisons retain 1344 × 768, 124 frames, stereo audio and eight PDD evaluations.
The separate dedicated Ref2VA route uses its released 50-step schedule. Play a row together, choose one soundtrack, and zoom into faces or hands.
Differences from a reference measure similarity; they do not prove which sample looks or sounds better. VC means our independent SM120 port, not the unreleased Nunchux H3 engine. This packet is for your perceptual review.</p>"""
    page += "<nav>" + nav + "</nav>" + "".join(sections)
    page += """<script>
const groups=[...document.querySelectorAll('section')];
for(const s of groups){const vs=[...s.querySelectorAll('video')];const audio=s.querySelector('.audio');
const listen=()=>vs.forEach((v,i)=>v.muted=i!==Number(audio.value));listen();audio.onchange=listen;
s.querySelector('.play').onclick=async()=>{for(const o of groups)if(o!==s)o.querySelectorAll('video').forEach(v=>v.pause());
const t=vs[0].ended?0:vs[0].currentTime;vs.forEach(v=>v.currentTime=t);listen();await Promise.all(vs.map(v=>v.play().catch(()=>{})));};
s.querySelector('.pause').onclick=()=>vs.forEach(v=>v.pause());s.querySelector('.restart').onclick=()=>vs.forEach(v=>v.currentTime=0);
vs[0].addEventListener('seeked',()=>{for(const v of vs.slice(1))if(Math.abs(v.currentTime-vs[0].currentTime)>.04)v.currentTime=vs[0].currentTime;});
vs[0].addEventListener('timeupdate',()=>{if(!vs[0].paused)for(const v of vs.slice(1))if(Math.abs(v.currentTime-vs[0].currentTime)>.15)v.currentTime=vs[0].currentTime;});
const zoom=()=>vs.forEach(v=>{v.style.transform=`scale(${s.querySelector('.zoom').value})`;v.style.transformOrigin=`${s.querySelector('.x').value}% ${s.querySelector('.y').value}%`;});
for(const cls of ['.zoom','.x','.y'])s.querySelector(cls).oninput=zoom;
}
</script></main></html>"""
    (output / "index.html").write_text(page)
    (output / "manifest.json").write_text(json.dumps(dict(groups=groups, unique_clips=len(copied)), indent=2))
    print(json.dumps(dict(groups=len(groups), unique_clips=len(copied), output=str(output))))


if __name__ == "__main__":
    main()
