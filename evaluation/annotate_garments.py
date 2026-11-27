#!/usr/bin/env python3
"""Build a portable, offline VITON-HD annotation package."""
import argparse
import csv
import json
import random
import shutil
from pathlib import Path

HTML = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>VITON-HD garment annotation</title>
<style>body{font:16px system-ui;max-width:1000px;margin:24px auto;padding:0 16px;background:#f7f8fa;color:#182233}main{background:white;padding:20px;border:1px solid #ddd;border-radius:12px}.images{display:flex;gap:20px}.images>div{flex:1;min-width:0}img{width:100%;height:390px;object-fit:contain;background:#eee}label{display:block;margin:12px 0}select,button,input{font:inherit;padding:8px}button{cursor:pointer;margin:4px}#status{color:#475569}textarea{width:95%}</style>
<h1>VITON-HD garment annotation</h1><p id="status"></p><main><h2 id="sample"></h2><div class="images"><div>Original person<img id="person" alt="Person"></div><div>Original garment<img id="cloth" alt="Garment"></div></div>
<p>Short: clearly above elbow. Medium: elbow or forearm. Long: approximately wrist. Sleeveless: no sleeves. Unclear: cannot judge.</p>
<label>Person sleeve length <select id="person_sleeve"></select></label><label>Garment sleeve length <select id="cloth_sleeve"></select></label><label>Significant occlusion of garment or arms <select id="occluded"><option value="">Select…</option><option>no</option><option>yes</option><option>unclear</option></select></label><label>Notes (optional)<br><textarea id="notes"></textarea></label>
<button id="prev">Previous</button><button id="next">Save & next</button><button id="skip">Skip for now</button><button id="export">Export CSV</button><label>Resume from exported CSV <input type="file" id="import" accept=".csv"></label><p>Export regularly. Browser storage may not persist for local files.</p></main>
<script>
const samples=__SAMPLES__; const fields=['sample_id','split','filename','person_sleeve','cloth_sleeve','occluded','notes']; const labels=['sleeveless','short','medium','long','unclear']; const $=id=>document.getElementById(id); const key='viton-annotations-'+__KEY__; let ratings={},i=0;
try{ratings=JSON.parse(localStorage.getItem(key)||'{}');}catch(e){}
for(const f of ['person_sleeve','cloth_sleeve']){$(f).add(new Option('Select…',''));for(const v of labels)$(f).add(new Option(v,v));}
function render(){const s=samples[i],r=ratings[s.sample_id]||{};$('sample').textContent=s.sample_id;$('person').src=s.person;$('cloth').src=s.cloth;for(const f of fields.slice(3))$(f).value=r[f]||'';$('status').textContent=`Case ${i+1} / ${samples.length} | Completed ${samples.filter(s=>ratings[s.sample_id]).length} / ${samples.length}`;$('prev').disabled=i===0;}
function persist(){try{localStorage.setItem(key,JSON.stringify(ratings));}catch(e){}}
function save(){const s=samples[i],r={sample_id:s.sample_id,split:s.split,filename:s.filename};for(const f of fields.slice(3))r[f]=$(f).value;if(!r.person_sleeve||!r.cloth_sleeve||!r.occluded){alert('Select all three labels before saving.');return false;}ratings[s.sample_id]=r;persist();return true;}
$('next').onclick=()=>{if(save()){if(i<samples.length-1)i++;render();}};$('prev').onclick=()=>{if(i>0)i--;render();};$('skip').onclick=()=>{if(i<samples.length-1)i++;render();};
const quote=v=>'"'+String(v??'').replaceAll('"','""')+'"';$('export').onclick=()=>{const rows=samples.map(s=>ratings[s.sample_id]).filter(Boolean);const csv=[fields.join(','),...rows.map(r=>fields.map(f=>quote(r[f])).join(','))].join('\r\n');const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.download='garment_annotations.csv';a.click();URL.revokeObjectURL(a.href);};
function parseCSV(t){let rows=[],row=[],v='',q=false;for(let j=0;j<t.length;j++){let c=t[j];if(c==='"'){if(q&&t[j+1]==='"'){v+='"';j++;}else q=!q;}else if(!q&&c===','){row.push(v);v='';}else if(!q&&(c==='\n'||c==='\r')){if(c==='\r'&&t[j+1]==='\n')j++;row.push(v);rows.push(row);row=[];v='';}else v+=c;}if(v||row.length){row.push(v);rows.push(row);}return rows;}
$('import').onchange=async e=>{const file=e.target.files[0];if(!file)return;const [header,...rows]=parseCSV((await file.text()).replace(/^\uFEFF/,''));if(!header||!fields.every(f=>header.includes(f))){alert('Invalid annotation CSV');return;}const ids=new Set(samples.map(s=>s.sample_id));for(const row of rows){const r=Object.fromEntries(header.map((f,j)=>[f,row[j]]));if(ids.has(r.sample_id)&&labels.includes(r.person_sleeve)&&labels.includes(r.cloth_sleeve)&&['yes','no','unclear'].includes(r.occluded))ratings[r.sample_id]=r;}persist();render();};
render();</script></html>'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--inventory', type=Path, default=Path('annotations/dataset_inventory.csv'))
    p.add_argument('--output', type=Path, default=Path('annotation_package'))
    p.add_argument('--train-count', type=int, default=80)
    p.add_argument('--test-count', type=int, default=150)
    p.add_argument('--train-offset', type=int, default=0)
    p.add_argument('--test-offset', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if min(a.train_count,a.test_count,a.train_offset,a.test_offset)<0:
        p.error('Counts and offsets must be nonnegative')
    with a.inventory.open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['valid']=='1']
    selected=[]
    for split,count,offset in [('train',a.train_count,a.train_offset),('test',a.test_count,a.test_offset)]:
        pool=sorted((r for r in rows if r['split']==split),key=lambda r:r['sample_id'])
        random.Random(a.seed).shuffle(pool)
        batch=pool[offset:offset+count]
        if len(batch)!=count:
            p.error(f'Not enough valid {split} samples for requested count and offset')
        selected.extend(batch)
    if not selected: p.error('No samples selected')
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'images').mkdir()
    samples=[]
    for r in selected:
        s={k:r[k] for k in ('sample_id','split','filename')}
        for field,role in [('person_image','person'),('cloth_image','cloth')]:
            src=a.dataset_root/r[field]
            dst=Path('images')/f"{r['sample_id']}_{role}{src.suffix}"
            shutil.copyfile(src,a.output/dst)
            s[role]=dst.as_posix()
        samples.append(s)
    import hashlib
    data=json.dumps(samples).replace('<','\\u003c')
    key=json.dumps(hashlib.sha256(data.encode()).hexdigest()[:16])
    (a.output/'annotate.html').write_text(HTML.replace('__SAMPLES__',data).replace('__KEY__',key),encoding='utf-8')
    with (a.output/'candidates.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['sample_id','split','filename','person','cloth']);w.writeheader();w.writerows(samples)
    print(f'Created {a.output}: {len(samples)} candidates ({a.train_count} train, {a.test_count} test).')

if __name__=='__main__':
    main()
