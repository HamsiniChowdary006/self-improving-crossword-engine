"""Render puzzle JSONs as one standalone playable HTML page.

No server, no dependencies, no model calls: the page embeds the puzzles
and checks guesses in the browser. Answers are in the page source (it is
a viewer for finished puzzles, not a cheat-proof game).
"""
import argparse
import json
import pathlib
import sys

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>News Crossword</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#faf7f2;color:#1c1c1c}
main{max-width:880px;margin:0 auto;padding:20px}
h1{font-size:22px} .sub{color:#666;margin-top:-8px}
.tabs button{margin:0 6px 14px 0;padding:7px 14px;border:1px solid #bbb;
 border-radius:999px;background:#fff;cursor:pointer}
.tabs button.on{background:#1c1c1c;color:#fff}
.wrap{display:flex;gap:24px;flex-wrap:wrap}
table{border-collapse:collapse}
td{width:38px;height:38px;border:1px solid #999;text-align:center;
 position:relative;background:#fff;font-weight:600;font-size:18px}
td.block{background:#1c1c1c;border-color:#1c1c1c}
td small{position:absolute;top:1px;left:3px;font-size:9px;color:#888}
td input{width:100%;height:100%;border:0;text-align:center;font:inherit;
 text-transform:uppercase;background:transparent;outline:none}
td.ok input{color:#177245} td.bad input{color:#c0392b}
.clues{flex:1;min-width:260px} ul.cl{list-style:none;padding:0} .clues h3{margin:4px 0}
.clues li{margin:6px 0;cursor:pointer} .clues li.sel{background:#ffe9a8}
button.act{padding:8px 16px;border:0;border-radius:8px;background:#1c1c1c;
 color:#fff;cursor:pointer;margin-right:8px}
#msg{font-weight:600;margin:10px 0}
.plays{margin-top:22px;font-size:14px} .plays td,.plays th{
 width:auto;height:auto;padding:5px 10px;font-size:14px;font-weight:400}
</style></head><body><main>
<h1>News Crossword</h1>
<p class="sub">Built by the self-improving creator. Pick a clue, type in the
grid, check when ready.</p>
<div class="tabs" id="tabs"></div>
<div class="wrap"><div id="grid"></div><div class="clues" id="clues"></div></div>
<p id="msg"></p>
<button class="act" id="check">Check</button>
<button class="act" id="reveal">Reveal</button>
<button class="act" id="clear">Clear</button>
<div class="plays" id="plays"></div>
</main><script>
const PUZZLES = __DATA__;
let cur = 0, sel = null;
const $ = id => document.getElementById(id);
const esc = x => String(x).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
function cellsOf(w){const c=[];for(let i=0;i<w.answer.length;i++)
 c.push(w.direction==="across"?[w.row-1,w.col-1+i]:[w.row-1+i,w.col-1]);return c;}
function render(){
 const p = PUZZLES[cur];
 $("tabs").innerHTML = PUZZLES.map((q,i)=>
  `<button class="${i===cur?"on":""}" onclick="cur=${i};sel=null;render()">
   ${esc(q.news_date)}</button>`).join("");
 const nums = {}; p.words.forEach(w=>nums[w.row+","+w.col]=w.id.replace(/[AD]$/,""));
 let t = "<table>";
 p.grid.forEach((row,r)=>{ t += "<tr>";
  [...row].forEach((ch,c)=>{ t += ch==="#" ? '<td class="block"></td>' :
   `<td>${nums[(r+1)+","+(c+1)]?`<small>${esc(nums[(r+1)+","+(c+1)])}</small>`:""}
    <input maxlength="1" data-r="${r}" data-c="${c}"></td>`;});
  t += "</tr>";});
 $("grid").innerHTML = t + "</table>";
 const list = d => p.words.filter(w=>w.direction===d).map(w=>
  `<li data-id="${esc(w.id)}" class="${sel===w.id?"sel":""}">
   <b>${esc(w.id)}</b> ${esc(w.clue)} (${w.answer.length})</li>`).join("");
 $("clues").innerHTML = `<h3>Across</h3><ul class="cl">${list("across")}</ul>
  <h3>Down</h3><ul class="cl">${list("down")}</ul>`;
 document.querySelectorAll(".clues li").forEach(li=>li.onclick=()=>{
  sel=li.dataset.id;
  document.querySelectorAll(".clues li").forEach(x=>
   x.classList.toggle("sel",x.dataset.id===sel));
  focusWord();});
 $("msg").textContent = "";
 const plays = p.plays || [];
 $("plays").innerHTML = plays.length ?
  "<h3>How the personas did</h3><table><tr><th>Persona</th><th>Solved</th>"+
  "<th>Gave up</th></tr>" + plays.map(x=>
   `<tr><td>${esc(x.persona)}</td><td>${esc(x.words_solved)}/${p.words.length}</td>
    <td>${x.gave_up?"yes":"no"}</td></tr>`).join("") + "</table>" : "";
 document.querySelectorAll("input").forEach(inp=>{
  inp.addEventListener("input",()=>{inp.value=inp.value.toUpperCase();
   if(!inp.value||!sel)return;
   const w=p.words.find(x=>x.id===sel); if(!w)return;
   const cs=cellsOf(w),i=cs.findIndex(([r,c])=>r==inp.dataset.r&&c==inp.dataset.c);
   if(i>=0&&i+1<cs.length)document.querySelector(
    `input[data-r="${cs[i+1][0]}"][data-c="${cs[i+1][1]}"]`).focus();});
  inp.addEventListener("focus",()=>{
   const inSel=sel&&cellsOf(p.words.find(x=>x.id===sel)||{answer:"",row:0,col:0,direction:"across"})
    .some(([r,c])=>r==inp.dataset.r&&c==inp.dataset.c);
   if(inSel)return;
   const w=p.words.find(x=>cellsOf(x).some(([r,c])=>r==inp.dataset.r&&c==inp.dataset.c));
   if(w){sel=w.id;document.querySelectorAll(".clues li").forEach(x=>
    x.classList.toggle("sel",x.dataset.id===sel));}});
  inp.addEventListener("keydown",e=>{if(e.key!=="Backspace"||inp.value||!sel)return;
   const w=p.words.find(x=>x.id===sel); if(!w)return;
   const cs=cellsOf(w),i=cs.findIndex(([r,c])=>r==inp.dataset.r&&c==inp.dataset.c);
   if(i>0){const prev=document.querySelector(
    `input[data-r="${cs[i-1][0]}"][data-c="${cs[i-1][1]}"]`);
    prev.focus();prev.value="";}});});
}
function focusWord(){const p=PUZZLES[cur],w=p.words.find(x=>x.id===sel);
 if(!w)return;const[r,c]=cellsOf(w)[0];
 document.querySelector(`input[data-r="${r}"][data-c="${c}"]`).focus();}
function guess(w){return cellsOf(w).map(([r,c])=>
 (document.querySelector(`input[data-r="${r}"][data-c="${c}"]`).value||""))
 .join("");}
$("check").onclick=()=>{const p=PUZZLES[cur];
 const n=p.words.filter(w=>guess(w)===w.answer).length;
 p.grid.forEach((row,r)=>[...row].forEach((ch,c)=>{if(ch==="#")return;
  const inp=document.querySelector(`input[data-r="${r}"][data-c="${c}"]`);
  inp.parentElement.classList.toggle("ok",inp.value===ch);
  inp.parentElement.classList.toggle("bad",!!inp.value&&inp.value!==ch);}));
 $("msg").textContent = n===p.words.length ?
  `Solved — all ${p.words.length} words.` : `${n} of ${p.words.length} correct.`;};
$("reveal").onclick=()=>{PUZZLES[cur].grid.forEach((row,r)=>[...row].forEach(
 (ch,c)=>{if(ch!=="#"){const inp=document.querySelector(
  `input[data-r="${r}"][data-c="${c}"]`);inp.value=ch;
  inp.parentElement.classList.remove("ok","bad");}}));
 $("msg").textContent="";};
$("clear").onclick=render;
render();
</script></body></html>
"""


def render(puzzles):
    if not puzzles:
        raise ValueError("no puzzles to render")
    data = json.dumps(puzzles).replace("<", "\\u003c")
    return PAGE.replace("__DATA__", data)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Render puzzle JSON files as a playable HTML page.")
    parser.add_argument("files", nargs="+", help="puzzle JSON files")
    parser.add_argument("--out", default="viewer.html")
    args = parser.parse_args(argv)
    puzzles = []
    for name in args.files:
        puzzles.append(json.loads(pathlib.Path(name).read_text(
            encoding="utf-8")))
    pathlib.Path(args.out).write_text(render(puzzles), encoding="utf-8")
    print(f"wrote {args.out} with {len(puzzles)} puzzle(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
