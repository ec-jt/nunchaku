"""Build a local, paired review of BF16 baseline quality diagnostics."""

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
    p.add_argument("--root", required=True, help="Experiment root containing artifacts/")
    p.add_argument("--output", required=True)
    p.add_argument("--include-native", action="store_true")
    p.add_argument("--native-parity", action="store_true", help="Review the 2×2 AdaLN/PDD arithmetic ablation")
    p.add_argument("--include-parity-serving", action="store_true", help="Also show paired all-VC FP4 serving clips")
    p.add_argument("--native-arithmetic", action="store_true", help="Native 50/8 controls and residual/QK factorial")
    args = p.parse_args()
    if args.include_parity_serving and not args.native_parity:
        p.error("--include-parity-serving requires --native-parity")
    if args.native_arithmetic and (args.native_parity or args.include_native):
        p.error("Choose one review study")
    root, output = Path(args.root), Path(args.output)
    a = root / "artifacts"
    new = a / "bf16-quality"
    output.mkdir(parents=True, exist_ok=False)
    (output / "media").mkdir()
    groups, sections = [], []
    esc = html.escape
    for index, title in (
        (1, "Speaking face"),
        (2, "Guitar hands"),
        (3, "Violin and face"),
        (4, "Hands and pocket watch"),
    ):
        original = (
            (a / "svdquant-quality/broad-bf16" / f"bf16-decoder-fp16-p{index}")
            if index < 3
            else (a / "fusion-acceptance/quality-ablation" / f"bf16-decoder-fp16-p{index}")
        )
        base = (
            new / ("base50-speech" if index == 1 else "base50-guitar") / f"decoded-{index}"
            if index < 3
            else a / ("bf16-preview" if index == 3 else "bf16-preview-4")
        )
        encoder = (
            new / ("pdd8-bf16te-face-watch" if index in (1, 4) else "pdd8-bf16te-instruments") / f"decoded-{index}"
        )
        structured = (
            new
            / ("pdd8-structured-face-watch" if index in (1, 4) else "pdd8-structured-instruments")
            / f"decoded-{index}"
        )
        prompts = json.loads((new / "original-prompts.json").read_text())
        rewritten = json.loads((Path(__file__).parent / "bf16_quality_prompts.json").read_text())
        group = dict(
            index=index,
            title=title,
            seed=1000 + index,
            prompt=prompts[index],
            structured_prompt=rewritten[index],
            clips=[],
        )
        cards, columns = [], []
        variants = [
            ("Current BF16 · 8 PDD", original, 8, "NVFP4 text encoder"),
            ("Original base · 50 evaluations", base, 50, "NVFP4 text encoder"),
            ("BF16 text encoder · 8 PDD", encoder, 8, "BF16 text encoder"),
            ("Structured prompt · 8 PDD", structured, 8, "NVFP4 text encoder"),
        ]
        if args.include_native:
            variants.append(
                (
                    "Native Diffusers · 8 PDD",
                    new / "native-pdd8" / f"decoded-{index}",
                    8,
                    "NVFP4 text encoder · unmerged PDD · native scheduler",
                )
            )
        if args.native_parity:
            variants = [
                (label, a / "native-parity" / arm / f"decoded-{index}", 8, "NVFP4 text encoder")
                for arm, label in (
                    ("current", "Current BF16 · merged PDD"),
                    ("exact", "Exact AdaLN only"),
                    ("separate", "Separate PDD only"),
                    ("both", "Exact AdaLN + separate PDD"),
                )
            ]
            variants.append(
                ("Native Diffusers control", new / "native-pdd8" / f"decoded-{index}", 8, "NVFP4 text encoder")
            )
            if args.include_parity_serving:
                for arm, label in (("current", "FP4 + VC8 · current AdaLN"), ("exact", "FP4 + VC8 · exact AdaLN")):
                    variants.append(
                        (
                            label,
                            a / "native-parity" / f"fp4-vc-{arm}" / f"pipeline-{(index - 1) * 3 + 1}.mp4",
                            8,
                            "Joint refit FP4 denoiser · FP4 decoder · all-eight VC · NVENC",
                        )
                    )
        if args.native_arithmetic:
            study = a / "native-arithmetic"
            group.pop("structured_prompt")
            group["conditioning"] = "Shared original NVFP4 text embeddings; resident encoding verified equal"
            variants = [
                (
                    "Native H3 · 50 evaluations · no PDD",
                    study / f"native50-{'a' if index < 3 else 'b'}" / f"decoded-{index}",
                    50,
                    "Original BF16 denoiser · native AdaLN/attention/scheduler",
                ),
                (
                    "Native H3 · 8 PDD evaluations",
                    new / "native-pdd8" / f"decoded-{index}",
                    8,
                    "Original BF16 denoiser · separate PDD",
                ),
            ]
            variants += [
                (
                    label,
                    study / f"bf16-{mode}" / f"decoded-{index}",
                    8,
                    "BF16 · exact AdaLN · separate PDD · FP16 decoder",
                )
                for mode, label in (
                    ("port", "BF16 · current arithmetic"),
                    ("residual", "BF16 · native residual"),
                    ("qk", "BF16 · native QK/RoPE"),
                    ("both", "BF16 · native residual + QK"),
                )
            ]
            variants += [
                (
                    label,
                    study / f"fp4-vc-{mode}" / f"pipeline-{(index-1)*3+1}.mp4",
                    8,
                    "Joint-refit FP4 · exact AdaLN · VC8 · FP4 decoder · NVENC",
                )
                for mode, label in (
                    ("port", "FP4 · current arithmetic"),
                    ("residual", "FP4 · native residual"),
                    ("qk", "FP4 · native QK/RoPE"),
                    ("both", "FP4 · native residual + QK"),
                )
            ]
        for number, (label, folder, steps, text) in enumerate(variants):
            source = folder if folder.suffix == ".mp4" else folder / "video.mp4"
            dest = f"media/p{index}-{number}.mp4"
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            shutil.copyfile(source, output / dest)
            frames, audio_channels = 0, None
            column = Image.new("RGB", (336, 1320), "#172033")
            draw = ImageDraw.Draw(column)
            draw.text((8, 8), label, fill="white")
            with av.open(str(source)) as container:
                if float(container.streams.video[0].average_rate) != 24.0:
                    raise ValueError(f"Wrong frame rate: {source}")
                audio_channels = len(container.streams.audio[0].layout.channels)
                for i, frame in enumerate(container.decode(video=0)):
                    if abs(float(frame.pts * frame.time_base) - i / 24) > 1e-7:
                        raise ValueError(f"Nonuniform timestamps: {source}")
                    if i == 0:
                        frame.to_image().save(output / (dest + ".jpg"), quality=95)
                    if i % 24 == 0:
                        y = 40 + (i // 24) * 210
                        column.paste(frame.to_image().resize((336, 192)), (0, y))
                        draw.text((8, y + 192), f"{i / 24:.2f} s", fill="white")
                    if frame.width != 1344 or frame.height != 768:
                        raise ValueError(f"Wrong dimensions: {source}")
                    frames += 1
            if frames != 124 or audio_channels != 2:
                raise ValueError(f"Wrong media shape: {source}")
            group["clips"].append(
                dict(
                    label=label,
                    file=dest,
                    source=str(source),
                    sha256=digest,
                    steps=steps,
                    text_encoder=text,
                    frames=frames,
                    audio_channels=audio_channels,
                    poster=dest + ".jpg",
                )
            )
            columns.append(column)
            cards.append(
                f'<article><h3>{esc(label)}</h3><div class="viewport"><video preload="metadata" playsinline muted src="{dest}" poster="{dest}.jpg"></video></div><a href="{dest}">Open original clip</a><p>{text}</p></article>'
            )
        sheet = Image.new("RGB", (336 * len(columns), 1320))
        for i, column in enumerate(columns):
            sheet.paste(column, (336 * i, 0))
        sheet_name = f"media/p{index}-moments.jpg"
        sheet.save(output / sheet_name, quality=95)
        group["contact_sheet"] = sheet_name
        groups.append(group)
        options = "".join(f'<option value="{i}">{esc(c["label"])}</option>' for i, c in enumerate(group["clips"]))
        pair_controls = (
            f'<div class="bar"><label>Compare <select class="pair-a">{options}</select></label>'
            f'<label>with <select class="pair-b">{options}</select></label>'
            '<label><input type="checkbox" class="show-all"> Show all variants</label></div>'
            if args.native_arithmetic
            else ""
        )
        sections.append(
            f"""<section id="p{index}"><h2>{esc(title)} · seed {1000 + index}</h2>
<p>Each column isolates a different part of the pipeline. The native control, when included, uses the released denoiser, unmerged adapter and scheduler while sharing cached text, initial noise and decoding. The 50-evaluation column removes the PDD adapter and uses the original base model. Different trajectories can change composition and identity, even with the same initial noise.</p>
<div class="bar"><button class="play">Play together</button><button class="pause">Pause</button><button class="start">Start</button><label>Soundtrack <select class="audio">{options}</select></label><label>Zoom <select class="zoom"><option value="1">Full frame</option><option value="2">2×</option><option value="3">3×</option></select></label><label>Left/right <input class="x" type="range" value="50"></label><label>Up/down <input class="y" type="range" value="50"></label></div>
<div class="bar"><label>Matched frame <input class="seek" type="range" min="0" max="123" value="0"></label><span class="position">0.00 s</span><span class="status"></span></div>
{pair_controls}<div class="clips">{''.join(cards)}</div><details><summary>Prompts and comparison limits</summary><h3>Original</h3><pre>{esc(prompts[index])}</pre><h3>Structured</h3><pre>{esc(rewritten[index])}</pre><p>BF16 denotes the denoiser. All columns use dense attention, full-precision layer transfers, the same FP16 video decoder, 1344 × 768, 124 frames and stereo. These capacity-sharded controls are not measurements of the 9.2 s / 11.1 s serving path. The previous serving preset and both reference routes remain available. Frame similarity is not used to rank perceptual quality.</p></details><details><summary>Six matched moments</summary><img src="{sheet_name}" alt="Comparison at seconds zero through five"></details></section>"""
        )
        if args.native_parity:
            sections[-1] = (
                sections[-1]
                .replace(
                    "Each column isolates a different part of the pipeline. The native control, when included, uses the released denoiser, unmerged adapter and scheduler while sharing cached text, initial noise and decoding. The 50-evaluation column removes the PDD adapter and uses the original base model.",
                    "The first four columns isolate exact AdaLN conditioning and separate PDD arithmetic independently and together. The fifth is the original Diffusers implementation. These five controls use eight evaluations, identical cached text, initial noise and decoding.",
                )
                .replace(f"<h3>Structured</h3><pre>{esc(rewritten[index])}</pre>", "")
            )
        if args.native_arithmetic:
            sections[-1] = (
                sections[-1]
                .replace(
                    "Each column isolates a different part of the pipeline. The native control, when included, uses the released denoiser, unmerged adapter and scheduler while sharing cached text, initial noise and decoding. The 50-evaluation column removes the PDD adapter and uses the original base model.",
                    "First compare native H3 at 50 evaluations without PDD against native H3 at eight PDD evaluations. The next four columns isolate residual and QK/RoPE arithmetic in BF16; the last four repeat that experiment on the optimized FP4/VC8 path. All share the original prompt, seed and starting noise.",
                )
                .replace(f"<h3>Structured</h3><pre>{esc(rewritten[index])}</pre>", "")
                .replace(
                    "All columns use dense attention, full-precision layer transfers, the same FP16 video decoder, 1344 × 768, 124 frames and stereo. These capacity-sharded controls are not measurements of the 9.2 s / 11.1 s serving path.",
                    "The first six columns use a BF16 denoiser, dense attention and the same FP16 decoder. Their times are capacity controls. The last four use the joint-refit FP4 denoiser, VC attention for all eight evaluations, compressed peer transfers, FP4 decoding and NVENC. FP4 weights contain merged PDD updates; these columns do not isolate quantization alone. All clips are 1344 × 768, 124 frames and stereo. All share NVFP4 text conditioning; the fresh resident encoder was checked against the cached embeddings.",
                )
            )
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>H3 baseline quality diagnostics</title><style>
body{margin:0;background:#101724;color:#edf2fc;font:16px/1.5 system-ui}main{max-width:1900px;margin:auto;padding:28px}h1{font-size:34px}h2{font-size:24px}h3{font-size:15px}a{color:#91beff}p{color:#bac8dc;max-width:1300px}.bar,nav{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:18px 0}section{padding:24px 0;border-top:1px solid #3a4960}.clips{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}.viewport{overflow:hidden;background:black;aspect-ratio:1.75}video{width:100%;height:100%;object-fit:contain}button,select{padding:7px;background:#263954;color:white;border:1px solid #65748b;border-radius:5px}label{font-size:13px}.status{color:#ffc79b}details{margin-top:20px}summary{cursor:pointer}img{max-width:100%}pre{white-space:pre-wrap;font:14px/1.6 system-ui;max-width:1300px}@media(max-width:1000px){.clips{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:600px){.clips{grid-template-columns:1fr}main{padding:14px}}
</style><main><h1>Faces, hands and fine detail</h1><p>Matched diagnostics for the BF16 baseline. Compare eight-step PDD with the original full-step model, higher-precision text conditioning, structured prompts, and the native Diffusers denoiser when included. No winner is preselected. Use the frame slider and zoom to inspect anatomy, contact with objects and temporal consistency; a sharper frame alone does not establish better geometry.</p><nav><a href="#p1">Speaking face</a><a href="#p2">Guitar hands</a><a href="#p3">Violin</a><a href="#p4">Pocket watch</a><a href="manifest.json">Provenance</a></nav>"""
    page += "".join(sections)
    if args.include_parity_serving:
        page = page.replace(
            "All columns use dense attention, full-precision layer transfers, the same FP16 video decoder, 1344 × 768, 124 frames and stereo.",
            "The five BF16 controls use dense attention, full-precision layer transfers and the same FP16 decoder. The two fast FP4 columns use the joint refit, all-eight VC attention, compressed peer transfers, FP4 decoding and NVENC. All clips are 1344 × 768, 124 frames and stereo.",
        )
    if args.native_parity:
        page = page.replace(
            "Matched diagnostics for the BF16 baseline. Compare eight-step PDD with the original full-step model, higher-precision text conditioning, structured prompts, and the native Diffusers denoiser when included.",
            "Exact conditioning and native PDD arithmetic: a paired 2×2 BF16 experiment with a native Diffusers reference. Every column keeps eight evaluations. Numerical similarity to the native model does not by itself establish better faces, hands or detail.",
        )
    if args.native_arithmetic:
        page = page.replace(
            "Matched diagnostics for the BF16 baseline. Compare eight-step PDD with the original full-step model, higher-precision text conditioning, structured prompts, and the native Diffusers denoiser when included.",
            "Original native H3 at 50 evaluations, native eight-step PDD, and paired residual/QK arithmetic experiments in BF16 and FP4. Compare the full-step model first to distinguish defects in the generator from distillation and implementation changes. Same-seed trajectories can still change identity and composition; pixel or latent similarity is not a perceptual quality ranking.",
        )
    vae_results = new / "native-vae/results.json"
    if args.include_native and vae_results.exists():
        page += '<section id="decoder"><h2>Decoder check on fixed latents</h2><p>Same current BF16 face/watch latents decoded with the released Diffusers VAE. This isolates decoding. The mean difference is about 0.07–0.10 on the 0–255 colour scale; these measurements do not rank image quality.</p>'
        for index in (1, 4):
            name = f"p{index}-comparison.jpg"
            shutil.copyfile(new / "native-vae" / name, output / "media" / name)
            page += f'<details><summary>{"Speaking face" if index == 1 else "Pocket watch"}: current versus native decoder</summary><img src="media/{name}" alt="Current and native VAE at matched times"></details>'
        shutil.copyfile(vae_results, output / "decoder-results.json")
        page += '<p><a href="decoder-results.json">Decoder measurements</a></p></section>'
    page += """<script>
for(const s of document.querySelectorAll('section')){
 const vs=[...s.querySelectorAll('video')], seek=s.querySelector('.seek'), status=s.querySelector('.status');
 if(!vs.length)continue;
 const active=()=>vs.filter(v=>!v.closest('article').hidden);
 const listen=()=>vs.forEach((v,i)=>v.muted=i!==Number(s.querySelector('.audio').value));listen();s.querySelector('.audio').onchange=listen;
 const ready=v=>v.readyState>=1?Promise.resolve():new Promise((resolve,reject)=>{v.addEventListener('loadedmetadata',resolve,{once:true});v.addEventListener('error',reject,{once:true});v.load()});
 const pause=()=>vs.forEach(v=>v.pause());
 const position=()=>{seek.value=Math.min(123,Math.round(active()[0].currentTime*24));s.querySelector('.position').textContent=(Number(seek.value)/24).toFixed(2)+' s'};
 const jump=async t=>{pause();const shown=active();await Promise.all(shown.map(ready));shown.forEach(v=>v.currentTime=Math.min(t,v.duration-0.001));seek.value=Math.round(t*24);s.querySelector('.position').textContent=t.toFixed(2)+' s'};
 s.querySelector('.play').onclick=async()=>{try{for(const other of document.querySelectorAll('video'))other.pause();const shown=active();await Promise.all(shown.map(ready));const t=shown[0].ended?0:shown[0].currentTime;shown.forEach(v=>v.currentTime=t);await Promise.all(shown.map(v=>v.play()));status.textContent=''}catch(e){status.textContent='Playback failed: '+e.message}};
 s.querySelector('.pause').onclick=pause;s.querySelector('.start').onclick=()=>jump(0).catch(e=>status.textContent=e.message);seek.oninput=()=>jump(Number(seek.value)/24).catch(e=>status.textContent=e.message);
 for(const v of vs){v.addEventListener('timeupdate',()=>{if(v===active()[0])position()});v.addEventListener('ended',()=>{if(v===active()[0])pause()})}
 if(s.querySelector('.pair-a')){
  const a=s.querySelector('.pair-a'),b=s.querySelector('.pair-b'),all=s.querySelector('.show-all'),audio=s.querySelector('.audio');b.value='1';
  const choose=()=>{pause();const selected=new Set([Number(a.value),Number(b.value)]);vs.forEach((v,i)=>v.closest('article').hidden=!all.checked&&!selected.has(i));for(const option of audio.options)option.disabled=!all.checked&&!selected.has(Number(option.value));if(!all.checked&&!selected.has(Number(audio.value)))audio.value=a.value;listen();jump(Number(seek.value)/24).catch(e=>status.textContent=e.message)};
  for(const el of [a,b,all])el.onchange=choose;choose();
 }
 const zoom=()=>vs.forEach(v=>{v.style.transform='scale('+s.querySelector('.zoom').value+')';v.style.transformOrigin=s.querySelector('.x').value+'% '+s.querySelector('.y').value+'%'});
 for(const el of s.querySelectorAll('.zoom,.x,.y'))el.oninput=zoom;
}
</script></main></html>"""
    (output / "index.html").write_text(page)
    (output / "manifest.json").write_text(json.dumps(groups, indent=2))
    print(json.dumps(dict(groups=len(groups), clips=sum(len(g["clips"]) for g in groups))))


if __name__ == "__main__":
    main()
