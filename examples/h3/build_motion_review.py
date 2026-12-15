"""Build a local, synchronized motion review from an explicit experiment manifest."""

import argparse
import hashlib
import html
import json
import shutil
from pathlib import Path


def main():
    import av

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    spec = json.loads(a.spec.read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    media = a.output / "media"
    media.mkdir()
    unique = {}
    for group in spec["groups"]:
        for reference in group.get("references", []):
            source = Path(reference["source"])
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if reference.get("sha256", digest) != digest:
                raise ValueError(f"Reference image identity changed: {source}")
            name = f"media/reference-{digest[:16]}{source.suffix.lower()}"
            shutil.copyfile(source, a.output / name)
            reference.update(file=name, sha256=digest)
        for clip in group["clips"]:
            source = Path(clip["source"])
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest not in unique:
                name = f"media/{len(unique):03d}.mp4"
                shutil.copyfile(source, a.output / name)
                with av.open(str(source)) as container:
                    if float(container.streams.video[0].average_rate) != 24:
                        raise ValueError(f"Unexpected frame rate: {source}")
                    if (
                        len(container.streams.audio) != 1
                        or len(container.streams.audio[0].codec_context.layout.channels) != 2
                    ):
                        raise ValueError(f"Expected one stereo audio stream: {source}")
                    frames = list(container.decode(video=0))
                    if len(frames) != 124 or (frames[0].width, frames[0].height) != (1344, 768):
                        raise ValueError(f"Unexpected review clip geometry: {source}")
                    poster = name + ".jpg"
                    frames[0].to_image().resize((672, 384)).save(a.output / poster, quality=92)
                unique[digest] = dict(file=name, poster=poster, frames=124, width=1344, height=768, fps=24, stereo=True)
            clip.update(unique[digest], sha256=digest)
    write_page(spec, a.output)
    (a.output / "manifest.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(json.dumps(dict(groups=len(spec["groups"]), unique_clips=len(unique), output=str(a.output))))


def write_page(spec, output):
    esc = html.escape
    sections = []
    for number, group in enumerate(spec["groups"]):
        options = "".join(f'<option value="{i}">{esc(c["label"])}</option>' for i, c in enumerate(group["clips"]))
        cards = "".join(
            f'<article><label>{side} <select class="pick">{options}</select></label><p class="note"></p>'
            '<div class="viewport"><video controls playsinline preload="none"></video></div><a class="original">Open full clip</a></article>'
            for side in ("Left", "Right")
        )
        references = "".join(
            f'<figure><img src="{esc(ref["file"])}" alt="{esc(ref["label"])}" style="max-height:220px;max-width:320px">'
            f'<figcaption>{esc(ref["label"])}</figcaption></figure>'
            for ref in group.get("references", [])
        )
        prompt = (
            f'<details><summary>Exact prompt</summary><p>{esc(group["prompt"])}</p></details>'
            if group.get("prompt")
            else ""
        )
        sections.append(
            f'<section id="g{number}" data-group="{number}"><h2>{esc(group["title"])}</h2><p>{esc(group["note"])}</p>'
            + prompt
            + f'<div class="bar">{references}</div>'
            + '<div class="bar"><button class="play">Play together</button><button class="pause">Pause</button>'
            '<label>Speed <select class="speed"><option value="1">1×</option><option value="0.5">0.5×</option><option value="0.25">0.25×</option></select></label>'
            '<label>Sound <select class="sound"><option value="0">Left</option><option value="1">Right</option><option value="-1">Muted</option></select></label>'
            '<label>Zoom <select class="zoom"><option value="1">Full frame</option><option value="2">2×</option><option value="3">3×</option></select></label>'
            '<label>Horizontal <input class="x" type="range" value="50"></label><label>Vertical <input class="y" type="range" value="50"></label></div>'
            '<div class="bar"><button class="prev">−1 frame</button><label>Frame <input class="seek" type="range" min="0" max="123" value="0" step="1"></label><button class="next">+1 frame</button><span class="position">0 / 123</span><span class="status"></span></div>'
            f'<div class="clips">{cards}</div></section>'
        )
    navigation = "".join(f'<a href="#g{i}">{esc(g["title"])}</a>' for i, g in enumerate(spec["groups"]))
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 motion ghosting review</title><style>
body{background:#101724;color:#edf2fc;font:16px/1.5 system-ui;margin:0}main{max-width:1700px;margin:auto;padding:28px}h1{font-size:34px}h2{font-size:24px}p{max-width:1250px;color:#bbc9dd}a{color:#9ec7ff}nav,.bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:16px 0}nav a{font-size:13px;background:#25324a;padding:6px;border-radius:4px}section{border-top:1px solid #35475f;padding:24px 0}.clips{display:grid;grid-template-columns:1fr 1fr;gap:16px}.viewport{aspect-ratio:1.75;overflow:hidden;background:#000}video{width:100%;height:100%;object-fit:contain}button,select{font:inherit;background:#263954;color:white;border:1px solid #76859a;border-radius:4px;padding:6px}label,.note,.status{font-size:13px}.note{min-height:3em}select.pick{max-width:85%}table{border-collapse:collapse}td,th{text-align:left;padding:8px 16px;border-bottom:1px solid #35475f}.status{color:#ffcb9f}@media(max-width:700px){.clips{grid-template-columns:1fr}main{padding:12px}}
</style><main><h1>H3 motion ghosting review</h1>"""
    page += "".join(f"<p>{esc(note)}</p>" for note in spec["summary"])
    page = page.replace("H3 motion ghosting review", esc(spec.get("title", "H3 motion ghosting review")))
    if spec.get("timings"):
        page += "<table><thead><tr><th>Configuration</th><th>Warm complete MP4</th></tr></thead><tbody>"
        page += "".join(
            f'<tr><td>{esc(row["label"])}</td><td>{row["seconds"]:.3f} s</td></tr>' for row in spec["timings"]
        )
        page += "</tbody></table>"
    page += "<nav>" + navigation + "</nav>" + "".join(sections)
    page += '<script type="application/json" id="data">' + json.dumps(spec).replace("<", "\\u003c") + "</script>"
    page += """<script>
const spec=JSON.parse(document.querySelector('#data').textContent),sections=[...document.querySelectorAll('section')];
const blind=spec.blind_pair&&new URLSearchParams(location.search).has('blind');
if(spec.blind_pair){
  const panel=document.createElement('p'),link=document.createElement('a');
  link.href=blind?'index.html':'?blind=1';
  link.textContent=blind?'Open labelled comparison':'Compare with labels hidden';
  panel.append(link);
  if(blind){
    panel.append(' · Sides are randomized for each pair. Pick a side or a tie to reveal both names. Choices reset on reload.');
    const table=document.querySelector('table');
    if(table)table.hidden=true;
    document.querySelector('h1').textContent='Moving hands · blind review';
  }
  document.querySelector('nav').before(panel);
}
for(const s of sections){const g=spec.groups[Number(s.dataset.group)],articles=[...s.querySelectorAll('article')],vs=articles.map(a=>a.querySelector('video')),seek=s.querySelector('.seek'),status=s.querySelector('.status');
if(blind){
  g.default_choices=spec.blind_pair.slice();
  if(crypto.getRandomValues(new Uint8Array(1))[0]&1)g.default_choices.reverse();
  const fields=[...s.querySelectorAll('.pick,.note,.original')];
  for(const field of fields)field.hidden=true;
  const bar=document.createElement('div');
  bar.className='bar';
  bar.append('Which looks more natural in motion?');
  for(const label of ['Left','Right','Tie','Skip']){
    const vote=document.createElement('button');
    vote.textContent=label;
    vote.onclick=()=>{
      const picks=g.default_choices.map(j=>g.clips[j].label);
      bar.textContent='Choice · '+label+'    |    Left · '+picks[0]+'    |    Right · '+picks[1];
      for(const field of fields)field.hidden=false;
    };
    bar.append(vote);
  }
  s.querySelector('.clips').before(bar);
}
const pause=()=>vs.forEach(v=>v.pause());
const settings=()=>vs.forEach((v,i)=>{v.muted=i!==Number(s.querySelector('.sound').value);v.playbackRate=Number(s.querySelector('.speed').value);v.style.transform=`scale(${s.querySelector('.zoom').value})`;v.style.transformOrigin=`${s.querySelector('.x').value}% ${s.querySelector('.y').value}%`;});
const pending=new WeakMap();
const metadata=v=>v.readyState>=1?Promise.resolve():new Promise((resolve,reject)=>{
  const finish=()=>{v.removeEventListener('loadedmetadata',ok);v.removeEventListener('error',fail);};
  const ok=()=>{finish();resolve();},fail=()=>{finish();reject(new Error('Video metadata unavailable'));};
  v.addEventListener('loadedmetadata',ok);v.addEventListener('error',fail);v.load();
});
// Simple local web servers can return the entire file for a byte-range request.
// Let the browser seek inside a local blob in that case. Keep file:// playback native.
const ready=v=>{
  if(pending.has(v))return pending.get(v);
  const url=v.src;
  const task=(async()=>{
    await metadata(v);
    if(v.src!==url||!/^https?:/.test(url)||(v.seekable.length&&v.seekable.end(0)>0))return;
    const response=await fetch(url);
    if(!response.ok)throw new Error('Could not read the comparison clip');
    const data=await response.blob();
    if(v.src!==url)return;
    v.src=URL.createObjectURL(data);
    await metadata(v);
    settings();
  })();
  pending.set(v,task);
  task.catch(()=>{if(pending.get(v)===task)pending.delete(v);});
  return task;
};
let ticket=0;
const jump=async n=>{
  const id=++ticket;
  pause();n=Math.min(123,Math.max(0,n));seek.value=n;
  status.textContent='Loading…';
  await Promise.all(vs.map(ready));
  if(id!==ticket)return;
  vs.forEach(v=>v.currentTime=n/24);
  s.querySelector('.position').textContent=`${n} / 123 · ${(n/24).toFixed(3)} s`;
  status.textContent='';
};
if(g.focus){
  const button=document.createElement('button'),reset=document.createElement('button');
  const {frame,x,y}=g.focus;
  button.textContent='Inspect frame '+frame+' at 3×';
  button.onclick=async()=>{
    s.querySelector('.zoom').value='3';
    s.querySelector('.x').value=Math.round(100*(3*x/1344-.5)/2);
    s.querySelector('.y').value=Math.round(100*(3*y/768-.5)/2);
    s.querySelector('.speed').value='0.25';
    settings();
    try{await jump(frame);}catch{status.textContent='Could not load this frame.';}
  };
  reset.textContent='Reset view';
  reset.onclick=()=>{
    for(const [key,value] of [['.zoom','1'],['.speed','1'],['.x','50'],['.y','50']])s.querySelector(key).value=value;
    settings();
  };
  s.querySelector('.prev').parentElement.prepend(button,reset);
}
articles.forEach((a,i)=>{
  const select=a.querySelector('.pick');
  select.value=String(g.default_choices?.[i]??i);
  const choose=async(preserve)=>{
    const frame=preserve?Number(seek.value):0;
    pause();
    const c=g.clips[Number(select.value)];
    pending.delete(vs[i]);
    if(vs[i].src.startsWith('blob:'))URL.revokeObjectURL(vs[i].src);
    vs[i].src=c.file;
    vs[i].poster=c.poster;
    a.querySelector('.note').textContent=c.note||'';
    a.querySelector('.original').href=c.file;
    status.textContent='';
    settings();
    if(preserve){
      try{await jump(frame);settings();}catch{status.textContent='Could not load this frame.';}
    }else{
      seek.value=0;
      s.querySelector('.position').textContent='0 / 123';
      vs.forEach(v=>{if(v.readyState>=1)v.currentTime=0;});
    }
  };
  select.onchange=()=>choose(Boolean(g.focus));
  choose(false);
});
s.querySelector('.play').onclick=async()=>{status.textContent='';sections.filter(x=>x!==s).forEach(x=>x.querySelectorAll('video').forEach(v=>v.pause()));try{await Promise.all(vs.map(ready));vs[1].currentTime=vs[0].ended?0:vs[0].currentTime;if(vs[0].ended)vs[0].currentTime=0;settings();await Promise.all(vs.map(v=>v.play()));}catch(e){status.textContent='Playback failed. Use Open full clip.';}};
s.querySelector('.pause').onclick=pause;seek.oninput=()=>jump(Number(seek.value)).catch(()=>status.textContent='Could not seek');s.querySelector('.prev').onclick=()=>jump(Number(seek.value)-1);s.querySelector('.next').onclick=()=>jump(Number(seek.value)+1);
vs[0].addEventListener('timeupdate',()=>{if(!vs[0].paused){seek.value=Math.min(123,Math.round(vs[0].currentTime*24));s.querySelector('.position').textContent=`${seek.value} / 123`;if(Math.abs(vs[1].currentTime-vs[0].currentTime)>.07)vs[1].currentTime=vs[0].currentTime;}});
for(const key of ['.speed','.sound','.zoom','.x','.y'])s.querySelector(key).oninput=settings;
}
</script></main></html>"""
    (output / "index.html").write_text(page)


if __name__ == "__main__":
    main()
