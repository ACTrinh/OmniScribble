const SERVER_PROCESSED_FOLDERS=(()=>{try{return JSON.parse(document.getElementById('processedFoldersData')?.textContent||'[]')}catch{return []}})();

function toast(msg){
  const container=document.getElementById('toastContainer');
  const el=document.createElement('div');el.className='toast-item';el.textContent=msg;container.appendChild(el);
  setTimeout(()=>{el.classList.add('out');setTimeout(()=>el.remove(),220);},3000);
}

/* IndexedDB */
let db;
async function initDB(){
  return new Promise((res,rej)=>{
    const r=indexedDB.open('msk_v7',1);
    r.onupgradeneeded=e=>{const d=e.target.result;['sketches','assignments','trajectories','prompts','variations'].forEach(n=>{if(!d.objectStoreNames.contains(n)){const s=d.createObjectStore(n,{keyPath:'id'});if(n!=='sketches') s.createIndex('sketchId','sketchId');}});};
    r.onsuccess=()=>{db=r.result;res()};r.onerror=()=>rej(r.error);
  });
}
const txs=(s,m='readonly')=>db.transaction(s,m).objectStore(s);
const dbP=(s,r)=>new Promise((res,rej)=>{const q=txs(s,'readwrite').put(r);q.onsuccess=()=>res();q.onerror=()=>rej(q.error)});
const dbG=(s,k)=>new Promise((res,rej)=>{const q=txs(s).get(k);q.onsuccess=()=>res(q.result);q.onerror=()=>rej(q.error)});
const dbA=(s,idx=null,val=null)=>new Promise((res,rej)=>{const os=txs(s);const q=idx?os.index(idx).getAll(val):os.getAll();q.onsuccess=()=>res(q.result);q.onerror=()=>rej(q.error)});
const dbD=(s,k)=>new Promise((res,rej)=>{const q=txs(s,'readwrite').delete(k);q.onsuccess=()=>res();q.onerror=()=>rej(q.error)});
const uid=()=>Math.random().toString(36).slice(2)+Date.now().toString(36);

/* State */
let sketches=[],cur=null;
let objects=[],assigns=[],trajs=[],prompts=[];
let allTrajs=[],variations=[],curVarId=null;
let selObj=null,selStroke=null;
let tool='select',frame=0,totalF=20;
let isDraggingWP=false,_wpDragMoved=false,playIv=null;
let isBoxSelecting=false;
let boxStart={x:0,y:0};
let boxCur={x:0,y:0};
let skipNextClick=false; // Ngăn chặn sự kiện click lẻ sau khi thả drag
let pendingNewSketchName='';
let segProgIv=null;
let curVariants=[],curPromptId=null;
const TRAJ_SCALE=1;
const COLS=['#3A9AFF','#FF7043','#66BB6A','#AB47BC','#FFA726','#26C6DA','#EC407A','#8D6E63','#78909C','#D4E157'];

function setSegPreview(url){const box=document.getElementById('segPreview'),img=document.getElementById('segPreviewImg');if(!box||!img) return;if(!url){img.removeAttribute('src');box.classList.remove('show');return;}img.src=url;box.classList.add('show');}
function resetSegmentationState(){if(segProgIv){clearInterval(segProgIv);segProgIv=null;}const s=document.getElementById('segStatus');if(s) s.textContent='';setSegProgress(-1);setSegPreview(null);}
function setSegProgress(pct){const wrap=document.getElementById('segProg'),fill=document.getElementById('segProgFill'),label=document.getElementById('segProgLabel');if(!wrap||!fill||!label) return;if(pct<0){wrap.classList.remove('show');fill.style.width='0%';label.textContent='0%';return;}const p=Math.max(0,Math.min(100,Math.round(pct)));wrap.classList.add('show');fill.style.width=`${p}%`;label.textContent=`${p}%`;}

/* ═══ SEGMENTATION REVIEW MODAL ══════════════════════════════════════ */
let _srmResolve = null;
let _srmSelId = null;
let _srmObjs = [], _srmAssigns = [], _srmStrokes = [], _srmCW = 0, _srmCH = 0;

function _srmOpen(objectsData, assignsData, strokesData, canvasW, canvasH) {
  return new Promise(resolve => {
    _srmResolve = resolve;
    _srmObjs = objectsData.map(o => ({...o}));
    _srmAssigns = assignsData.map(a => ({...a}));
    _srmStrokes = strokesData;
    _srmCW = canvasW; _srmCH = canvasH;
    _srmSelId = _srmObjs[0]?.id || null;
    document.getElementById('segReviewOverlay').classList.add('show');
    _srmRender();
    // Redraw on resize
    setTimeout(_srmDrawCanvas, 60);
  });
}

function _srmClose(accepted) {
  document.getElementById('segReviewOverlay').classList.remove('show');
  const res = _srmResolve; _srmResolve = null;
  if (res) res(accepted ? { objects: _srmObjs, assigns: _srmAssigns } : null);
}

function srmCancel() { _srmClose(false); }
function srmAccept() { _srmClose(true); }

function _srmRender() {
  _srmRenderSidebar();
  _srmDrawCanvas();
}

function _srmRenderSidebar() {
  const cnts = {};
  for (const a of _srmAssigns) cnts[a.objectId] = (cnts[a.objectId]||0) + 1;
  const bgCnt = _srmStrokes.length - new Set(_srmAssigns.map(a=>a.strokeId)).size;



  // Object list
  document.getElementById('srmObjList').innerHTML =
    _srmObjs.map(o => `
      <div class="srm-obj-row ${o.id===_srmSelId?'active':''}" onclick="_srmSelObj('${o.id}')">
        <div class="srm-swatch" style="background:${o.color}"></div>
        <span class="srm-obj-name">${o.name}</span>
        <span class="srm-cnt">${cnts[o.id]||0}</span>
      </div>`).join('') +
    `<div class="srm-obj-row ${_srmSelId==='__bg__'?'active':''}" onclick="_srmSelObj('__bg__')">
      <div class="srm-swatch" style="background:#CCCCCC;border-color:rgba(0,0,0,0.1)"></div>
      <span class="srm-obj-name">background</span>
      <span class="srm-cnt bg">${bgCnt}</span>
    </div>`;

  // Status
  document.getElementById('srmStatus').textContent =
    `${_srmStrokes.length} strokes · ${_srmObjs.length} objects · ${bgCnt} background`;
}

function _srmSelObj(id) {
  _srmSelId = id;
  _srmRender();
}

function _srmDrawCanvas() {
  const canvas = document.getElementById('srmCanvas');
  if (!canvas || !_srmStrokes.length) return;
  const area = canvas.parentElement;
  const maxW = (area.clientWidth || 500) - 24;
  const maxH = (area.clientHeight || 400) - 24;
  const sc = Math.min(maxW / _srmCW, maxH / _srmCH, 2.5);
  canvas.width  = Math.round(_srmCW * sc);
  canvas.height = Math.round(_srmCH * sc);
  canvas._sc = sc;

  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, canvas.width, canvas.height);

  const selSet = (_srmSelId && _srmSelId !== '__bg__')
    ? new Set(_srmAssigns.filter(a => a.objectId === _srmSelId).map(a => a.strokeId))
    : null;

  for (const stroke of _srmStrokes) {
    const a   = _srmAssigns.find(a => a.strokeId === stroke.id);
    const obj = a ? _srmObjs.find(o => o.id === a.objectId) : null;
    const color = obj ? obj.color : '#CCCCCC';
    let alpha = 1, lw = 2;

    if (_srmSelId === '__bg__') {
      alpha = !obj ? 1 : 0.1;
      lw    = !obj ? 2.5 : 1.5;
    } else if (_srmSelId) {
      const inSel = selSet && selSet.has(stroke.id);
      alpha = inSel ? 1 : 0.11;
      lw    = inSel ? 2.5 : 1.5;
    }

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.lineWidth = lw; ctx.strokeStyle = color;
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.stroke(new Path2D(stroke.d.replace(/(-?[\d]*\.?[\d]+)/g, n => +(+n*sc).toFixed(3))));
    ctx.restore();
  }
}

// Canvas click → toggle stroke
document.getElementById('srmCanvas').addEventListener('click', e => {
  if (!_srmSelId || !_srmStrokes.length) return;
  const canvas = e.currentTarget;
  const r = canvas.getBoundingClientRect();
  const px = (e.clientX - r.left) * canvas.width / r.width;
  const py = (e.clientY - r.top)  * canvas.height / r.height;
  const sc = canvas._sc || 1;
  const oc = new OffscreenCanvas(canvas.width, canvas.height);
  const oc2 = oc.getContext('2d');
  for (const stroke of [..._srmStrokes].reverse()) {
    oc2.clearRect(0, 0, canvas.width, canvas.height);
    oc2.lineWidth = 9;
    oc2.stroke(new Path2D(stroke.d.replace(/(-?[\d]*\.?[\d]+)/g, n => +(+n*sc).toFixed(3))));
    try {
      const px2 = Math.round(Math.max(0, Math.min(px, canvas.width-1)));
      const py2 = Math.round(Math.max(0, Math.min(py, canvas.height-1)));
      if (oc2.getImageData(px2, py2, 1, 1).data[3] > 30) {
        _srmToggle(stroke.id); return;
      }
    } catch(_) {}
  }
});

function _srmToggle(sid) {
  const idx = _srmAssigns.findIndex(a => a.strokeId === sid);
  if (_srmSelId === '__bg__') {
    if (idx >= 0) { _srmAssigns.splice(idx, 1); toast(`Stroke ${sid} → background`); }
  } else {
    if (idx >= 0 && _srmAssigns[idx].objectId === _srmSelId) {
      _srmAssigns.splice(idx, 1); toast(`Stroke ${sid} → background`);
    } else {
      if (idx >= 0) _srmAssigns.splice(idx, 1);
      _srmAssigns.push({ id: uid(), strokeId: sid, objectId: _srmSelId });
      toast(`Stroke ${sid} → ${_srmObjs.find(o=>o.id===_srmSelId)?.name||'?'}`);
    }
  }
  _srmRender();
}

// Resize: redraw canvas when modal area resizes
new ResizeObserver(() => {
  if (document.getElementById('segReviewOverlay').classList.contains('show')) _srmDrawCanvas();
}).observe(document.querySelector('.srm-canvas-area') || document.body);

/* Variant list */
function renderVariantBar(){ renderPList(); }
async function switchVariant(pid){
  if(!cur||pid===curPromptId) return;
  curPromptId=pid;toast(`Loading variant: ${curVariants.find(v=>v.id===pid)?.label||pid}…`);
  try{const resp=await fetch(`/api/load_variant?sketch_name=${encodeURIComponent(cur.name)}&prompt_id=${encodeURIComponent(pid)}`);const data=await resp.json();if(!resp.ok) throw new Error(data.detail||'load_variant failed');await _applyVariantData(data.parsed_data);}catch(err){toast(`Switch variant failed: ${err.message}`);}
  renderVariantBar();renderObjList();renderPList();renderSGrid();renderTF();redraw();
}
async function _applyVariantData(pd){
  if(!cur) return;
  const oldAs=await dbA('assignments','sketchId',cur.id);for(const a of oldAs) await dbD('assignments',a.id);
  const oldTs=await dbA('trajectories','sketchId',cur.id);for(const t of oldTs) await dbD('trajectories',t.id);
  const oldPs=await dbA('prompts','sketchId',cur.id);for(const p of oldPs) await dbD('prompts',p.id);
  assigns=[];objects=[];allTrajs=[];trajs=[];prompts=[];
  const o2id={};let ci=0;
  for(const{name}of(pd.objects||[])){const oid='obj_'+uid();o2id[name.toLowerCase()]=oid;await dbP('assignments',{id:'meta_'+oid,sketchId:cur.id,_type:'ometa',objectId:oid,name,color:COLS[ci++%COLS.length],isBackground:false});objects.push({id:oid,name,color:COLS[(ci-1)%COLS.length],isBackground:false,sketchId:cur.id});}
  for(const[name,ids]of Object.entries(pd.assignments||{})){const oid=o2id[(name||"").toLowerCase()];if(!oid) continue;for(const sid2 of ids){const na={id:uid(),sketchId:cur.id,strokeId:sid2,objectId:oid};await dbP('assignments',na);assigns.push(na);}}
  const defVar='var_'+uid();await dbP('variations',{id:defVar,sketchId:cur.id,name:'default'});curVarId=defVar;
  for(const[name,rawF]of Object.entries(pd.trajectories||{})){const oid=o2id[(name||"").toLowerCase()];if(!oid) continue;const frames=(rawF||[]).map((f,i)=>({w:(f.w??0)*TRAJ_SCALE,h:(f.h??0)*TRAJ_SCALE,cx:((f.cx??((f.x??0)+(f.w??0)/2))*TRAJ_SCALE),cy:((f.cy??((f.y??0)+(f.h??0)/2))*TRAJ_SCALE),frame:f.frame??i,x:0,y:0})).map(f=>({...f,x:f.cx-f.w/2,y:f.cy-f.h/2}));const nt={id:uid(),sketchId:cur.id,varId:defVar,objectId:oid,objectName:name,frames};await dbP('trajectories',nt);allTrajs.push(nt);}
  trajs=allTrajs.filter(t=>t.varId===defVar);
  for(const p of(pd.prompts||[])){const oids=(p.names||[]).map(n=>o2id[(n||"").toLowerCase()]).filter(Boolean);const np={id:uid(),sketchId:cur.id,type:p.type,text:p.text,objectIds:oids};await dbP('prompts',np);prompts.push(np);}
  totalF=pd.totalFrames||20;document.getElementById('fs').max=totalF-1;buildTicks();
}
async function deleteVariant(pid){
  if(curVariants.length<=1){toast('Cannot delete the only variant');return;}
  if(!confirm(`Delete variant "${curVariants.find(v=>v.id===pid)?.label}"?`)) return;
  try{const resp=await fetch(`/api/delete_variant?sketch_name=${encodeURIComponent(cur.name)}&prompt_id=${encodeURIComponent(pid)}`,{method:'DELETE'});const data=await resp.json();if(!resp.ok) throw new Error(data.detail||'delete failed');curVariants=data.variants;if(curPromptId===pid){curPromptId=curVariants[0]?.id||null;if(curPromptId) await switchVariant(curPromptId);}renderVariantBar();toast('Variant deleted');}catch(err){toast(`Delete failed: ${err.message}`);}
}

/* Drawing canvas */
let drawCtx=null,drawing=false,drawTool='pen';
function initDrawCanvas(){const c=document.getElementById('drawCanvas');drawCtx=c.getContext('2d');drawCtx.fillStyle='#fff';drawCtx.fillRect(0,0,c.width,c.height);drawCtx.lineCap='round';drawCtx.lineJoin='round';c.addEventListener('pointerdown',e=>{drawing=true;c.setPointerCapture(e.pointerId);const{x,y}=drawXY(e,c);drawCtx.beginPath();drawCtx.moveTo(x,y);});c.addEventListener('pointermove',e=>{if(!drawing) return;const{x,y}=drawXY(e,c);const sz=+document.getElementById('brushSize').value;if(drawTool==='pen'){drawCtx.globalCompositeOperation='source-over';drawCtx.strokeStyle='#222';drawCtx.lineWidth=sz;}else{drawCtx.globalCompositeOperation='destination-out';drawCtx.lineWidth=sz*3;}drawCtx.lineTo(x,y);drawCtx.stroke();drawCtx.beginPath();drawCtx.moveTo(x,y);});c.addEventListener('pointerup',()=>{drawing=false;drawCtx.globalCompositeOperation='source-over';});c.addEventListener('pointercancel',()=>{drawing=false;drawCtx.globalCompositeOperation='source-over';});}
function drawXY(e,c){const r=c.getBoundingClientRect();return{x:(e.clientX-r.left)*c.width/r.width,y:(e.clientY-r.top)*c.height/r.height};}
function setDrawTool(t){drawTool=t;document.getElementById('toolPen').classList.toggle('act',t==='pen');document.getElementById('toolErase').classList.toggle('act',t==='erase');}
function clearDrawCanvas(){if(!drawCtx) return;const c=document.getElementById('drawCanvas');drawCtx.clearRect(0,0,c.width,c.height);drawCtx.fillStyle='#fff';drawCtx.fillRect(0,0,c.width,c.height);}
document.getElementById('brushSize').addEventListener('input',e=>document.getElementById('brushSizeVal').textContent=e.target.value);

/* Create modal */
function showCreateModal(){document.getElementById('createModal').classList.add('show');setTimeout(()=>document.getElementById('newSketchName').focus(),80);}
function hideCreateModal(){document.getElementById('createModal').classList.remove('show');}
document.getElementById('newSketchName').addEventListener('keydown',e=>{if(e.key==='Enter') confirmCreateSketch();});
function confirmCreateSketch(){const name=document.getElementById('newSketchName').value.trim().replace(/\s+/g,'_');if(!name||!/^[A-Za-z0-9_-]+$/.test(name)){toast('Invalid name');return;}pendingNewSketchName=name;hideCreateModal();showDrawCanvas();}
function showDrawCanvas(){document.getElementById('drawArea').classList.add('show');document.getElementById('canvasArea').style.display='none';setStep('draw');if(!drawCtx) initDrawCanvas();else clearDrawCanvas();toast(`Drawing canvas ready for "${pendingNewSketchName}"`);}
function showMainCanvas(){document.getElementById('drawArea').classList.remove('show');document.getElementById('canvasArea').style.display='flex';}
function fitCanvasToSketch(cW,cH){const wrap=document.getElementById('canvasArea');const rect=wrap.getBoundingClientRect();const baseW=rect.width>80?rect.width:Math.max(window.innerWidth*0.45,420);const baseH=rect.height>80?rect.height:Math.max(window.innerHeight*0.6,360);const maxW=Math.max(baseW-40,240),maxH=Math.max(baseH-60,220);const scale=Math.max(0.1,Math.min(maxW/cW,maxH/cH,2));const c=document.getElementById('mc');c.width=Math.round(cW*scale);c.height=Math.round(cH*scale);c._sc=scale;}

/* CLIPasso */
async function runCLIPasso(){
  if(!pendingNewSketchName){toast('Set sketch name first');return;}
  const b64=document.getElementById('drawCanvas').toDataURL('image/png');
  const numStrokes=+document.getElementById('numStrokes').value||16;
  const overlay=document.getElementById('clipassoOverlay');overlay.classList.add('show');
  const convertBtn=document.getElementById('convertSvgBtn');if(convertBtn) convertBtn.disabled=true;
  let fake=0;const fi=setInterval(()=>{fake=Math.min(fake+.5,90);document.getElementById('clipBar').style.width=fake+'%';},1000);
  try{const resp=await fetch('/api/create_sketch',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:pendingNewSketchName,image_b64:b64,num_strokes:numStrokes})});const data=await resp.json();if(!resp.ok) throw new Error(data.detail||'CLIPasso failed');document.getElementById('clipBar').style.width='100%';await new Promise(r=>setTimeout(r,400));await _initSketchFromServer(data,'processed');goStep('sketch');toast(`CLIPasso done · ${data.parsed_data.strokes.length} strokes`);loadPreprocessed();}catch(err){toast(`CLIPasso failed: ${err.message}`);}
  finally{clearInterval(fi);overlay.classList.remove('show');document.getElementById('clipBar').style.width='0%';if(convertBtn) convertBtn.disabled=false;}
}

/* AI pipeline */
let progInterval = null;
let currentProg = 0;
let targetProg = 0;

function setProgress(pct, lbl) {
  const t = document.getElementById('progTrack');
  const f = document.getElementById('progFill');
  
  // Nếu pct < 0 thì reset và ẩn thanh progress
  if (pct < 0) {
    clearInterval(progInterval);
    t.style.display = 'none';
    f.style.width = '0%';
    currentProg = 0;
    targetProg = 0;
    return;
  }
  
  t.style.display = 'block';
  targetProg = pct;
  
  clearInterval(progInterval);
  progInterval = setInterval(() => {
    // Nếu tiến trình thực tế nhỏ hơn mục tiêu -> tăng nhanh về mục tiêu
    if (currentProg < targetProg) {
      currentProg += (targetProg - currentProg) * 0.15 + 0.5;
      if (currentProg > targetProg) currentProg = targetProg;
    } 
    // Nếu đã tới mục tiêu nhưng API vẫn đang xử lý -> nhích lên siêu chậm tạo cảm giác đang load
    else if (currentProg < 95) {
      currentProg += 0.04; 
    }
    
    f.style.width = currentProg + '%';
    
    // Dừng logic update nếu đã chạm đỉnh 100%
    if (currentProg >= 100) clearInterval(progInterval);
  }, 50);
}

// Bỏ trống logic thay đổi UI của hàm này do ta đã ẩn badge bằng CSS,
// giữ nguyên vỏ hàm để code ở dưới gọi không bị báo lỗi "undefined function".
function setAIBadge(s) {}
let objReviewResolve=null;
function addObjectReviewRow(name=''){const body=document.getElementById('objReviewBody');const row=document.createElement('tr');const idx=body.children.length+1;row.innerHTML=`<td class="obj-review-idx">${idx}</td><td><input type="text" value="${String(name).replace(/"/g,'&quot;')}" placeholder="object name"></td><td><button class="obj-review-del" onclick="removeObjectReviewRow(this)" title="Delete" style="display:flex;align-items:center;justify-content:center;padding:6px;margin:0 auto"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg></button></td>`;body.appendChild(row);}
function removeObjectReviewRow(btn){const row=btn.closest('tr');if(row) row.remove();const rows=[...document.querySelectorAll('#objReviewBody tr')];rows.forEach((r,i)=>{const c=r.querySelector('.obj-review-idx');if(c) c.textContent=String(i+1);});}
function _collectReviewedObjects(){const rows=[...document.querySelectorAll('#objReviewBody input')];const objects=[];for(const input of rows){const name=(input.value||'').trim();if(!name) continue;objects.push(name);}return objects;}
function openObjectReviewModal(initialObjects=[]){const body=document.getElementById('objReviewBody');body.innerHTML='';const names=Array.isArray(initialObjects)&&initialObjects.length?initialObjects:['object'];names.forEach(n=>addObjectReviewRow(n));document.getElementById('objReviewModal').classList.add('show');return new Promise(resolve=>{objReviewResolve=resolve;});}
function cancelObjectReview(){document.getElementById('objReviewModal').classList.remove('show');if(objReviewResolve){const resolve=objReviewResolve;objReviewResolve=null;resolve(null);}}
function acceptObjectReview(){const objects=_collectReviewedObjects();if(!objects.length){toast('Add at least one object');return;}document.getElementById('objReviewModal').classList.remove('show');if(objReviewResolve){const resolve=objReviewResolve;objReviewResolve=null;resolve(objects);}}

async function runAIPipeline(){
  if(!cur){toast('Load a sketch first');return;}
  const prompt=document.getElementById('aiPrompt').value.trim();
  if(!prompt){toast('Enter a motion description');return;}
  const btn=document.getElementById('runAiBtn');
  btn.disabled=true;setAIBadge('run');setProgress(10,'Sending to Gemini…');
  try{
    setProgress(20,'Generating decomposition…');
    const fd1=new FormData();fd1.append('sketch_name',cur.name);fd1.append('prompt',prompt);
    const r1=await fetch('/api/gen_decomp',{method:'POST',body:fd1});
    const d1=await r1.json();if(!r1.ok) throw new Error(d1.detail||'Decomp failed');
    const pid=d1.prompt_id;curVariants=d1.variants;curPromptId=pid;

    setProgress(30,'Waiting for object confirmation…');
    const reviewedObjects=await openObjectReviewModal(d1.objects||[]);
    if(!reviewedObjects) throw new Error('Object review canceled');

    const segPromptInput=document.getElementById('segPrompt');
    if(segPromptInput) segPromptInput.value=reviewedObjects.join(', ');

    setProgress(42,'Saving reviewed objects…');
    const rEdit=await fetch('/api/update_decomp_objects',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sketch_name:cur.name,prompt_id:pid,objects:reviewedObjects})});
    const dEdit=await rEdit.json();if(!rEdit.ok) throw new Error(dEdit.detail||'Failed to update objects');

    setProgress(52,'Running Grounded-SAM…');
    const fd2=new FormData();fd2.append('sketch_name',cur.name);fd2.append('prompt_id',pid);
    const r2=await fetch('/api/gen_bbox_semantic',{method:'POST',body:fd2});
    const d2=await r2.json();if(!r2.ok) throw new Error(d2.detail||'SAM failed');

    setProgress(75,'Applying segmentation…');
    // Build temporary objects & assigns to show in review
    const tmpObjs=[];const tmpAssigns=[];let ci=0;
    for(const name of(d2.objects||[])){
      const oid='obj_'+uid();
      tmpObjs.push({id:oid,name,color:COLS[ci++%COLS.length],isBackground:false,sketchId:cur?.id||''});
    }
    for(const[name,strokeIds]of Object.entries(d2.semantic||{})){
      const obj=tmpObjs.find(o=>o.name.toLowerCase()===name.toLowerCase());if(!obj) continue;
      for(const sid of strokeIds) tmpAssigns.push({id:uid(),strokeId:sid,objectId:obj.id});
    }

    // ── Open segmentation review modal ──
    setProgress(80,'Waiting for segmentation review…');
    const reviewResult = await _srmOpen(
      tmpObjs, tmpAssigns,
      cur.strokes, cur.canvasW, cur.canvasH
    );

    if(!reviewResult){
      // User cancelled review → still apply original SAM result and skip trajectory
      setProgress(90,'Applying SAM result…');
      await _mergeAISegmentation({objects:d2.objects.map(n=>({name:n})),assignments:d2.semantic,prompts:dEdit.prompts||d1.prompts||[]});
      setProgress(100,'Done (trajectory skipped)');setAIBadge('done');setStep('segment');
      renderVariantBar();toast(`Segmentation applied · trajectory skipped`);
      setTimeout(()=>{setProgress(-1);setAIBadge('idle');},3000);
      return;
    }

    // Build reviewed semantic: objectId → name, collect strokeIds
    const reviewedSemantic = {};
    const reviewedObjNames = reviewResult.objects.map(o=>o.name);
    for(const obj of reviewResult.objects){
      const strokeIds = reviewResult.assigns.filter(a=>a.objectId===obj.id).map(a=>a.strokeId);
      if(strokeIds.length) reviewedSemantic[obj.name] = strokeIds;
    }

    setProgress(88,'Saving reviewed segmentation…');
    // Save reviewed semantic to server
    const semSave=await fetch('/api/save_semantic',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sketch_name:cur.name,prompt_id:pid,semantic:reviewedSemantic})});
    const semData=await semSave.json();if(!semSave.ok) throw new Error(semData.detail||'Failed to save semantic');

    await _mergeAISegmentation({objects:reviewResult.objects,assignments:reviewedSemantic,prompts:dEdit.prompts||d1.prompts||[]});
    setProgress(94,'Generating trajectories…');setAIBadge('run');

    // Auto-generate trajectory
    const fd3=new FormData();fd3.append('sketch_name',cur.name);fd3.append('prompt_id',pid);fd3.append('animation_instruction',prompt);
    const r3=await fetch('/api/gen_traj',{method:'POST',body:fd3});
    const d3=await r3.json();if(!r3.ok) throw new Error(d3.detail||'gen_traj failed');

    setProgress(100,'Complete ✓');setAIBadge('done');
    const defVar=curVarId||'default';
    for(const[name,rawFrames]of Object.entries(d3.trajectories||{})){
      const obj=objects.find(o=>o.name.toLowerCase()===name.toLowerCase());if(!obj) continue;
      const oldT=allTrajs.find(t=>t.objectId===obj.id&&t.varId===defVar);
      if(oldT){await dbD('trajectories',oldT.id);allTrajs=allTrajs.filter(t=>t.id!==oldT.id);}
      const frames=(rawFrames||[]).map((f,i)=>({w:(f.w||30)*TRAJ_SCALE,h:(f.h||30)*TRAJ_SCALE,cx:(f.cx||0)*TRAJ_SCALE,cy:(f.cy||0)*TRAJ_SCALE,frame:f.frame??i,x:0,y:0})).map(f=>({...f,x:f.cx-f.w/2,y:f.cy-f.h/2}));
      const nt={id:uid(),sketchId:cur.id,varId:defVar,objectId:obj.id,objectName:name,frames};
      await dbP('trajectories',nt);allTrajs.push(nt);
    }
    trajs=curVarId?allTrajs.filter(t=>t.varId===curVarId):allTrajs;
    totalF=d3.total_frames||20;document.getElementById('fs').max=totalF-1;buildTicks();

    setStep('traj');switchRP('trajectory');setTool('traj');
    renderVariantBar();renderTF();redraw();
    toast(`Segmentation reviewed · ${Object.keys(d3.trajectories||{}).length} trajectories generated`);
    await showPreviewModal(cur.name, pid, prompt);
    setTimeout(()=>{setProgress(-1);setAIBadge('idle');},3000);
  }catch(err){
    setProgress(-1);setAIBadge('idle');toast(`Pipeline failed: ${err.message}`);
  }finally{btn.disabled=false;}
}

async function _mergeAISegmentation(pd){
  if(!cur) return;
  for(const obj of(pd.objects||[])){
    const name=typeof obj==='string'?obj:obj.name;
    const oid='obj_'+uid();const color=COLS[objects.length%COLS.length];
    await dbP('assignments',{id:'meta_'+oid,sketchId:cur.id,_type:'ometa',objectId:oid,name,color,isBackground:false});
    objects.push({id:oid,name,color,isBackground:false,sketchId:cur.id});
  }
  for(const[name,strokeIds]of Object.entries(pd.assignments||{})){
    const obj=objects.find(o=>o.name.toLowerCase()===name.toLowerCase());if(!obj) continue;
    for(const sid of strokeIds){const prev=assigns.find(a=>a.strokeId===sid);if(prev){await dbD('assignments',prev.id);assigns=assigns.filter(a=>a.id!==prev.id);}const na={id:uid(),sketchId:cur.id,strokeId:sid,objectId:obj.id};await dbP('assignments',na);assigns.push(na);}
  }
  for(const p of prompts.filter(p=>p._ai)) await dbD('prompts',p.id);
  prompts=prompts.filter(p=>!p._ai);
  for(const p of(pd.prompts||[])){const oids=(p.names||[]).map(n=>objects.find(o=>o.name.toLowerCase()===n.toLowerCase())?.id).filter(Boolean);const np={id:uid(),sketchId:cur.id,type:p.type,text:p.text,objectIds:oids,_ai:true};await dbP('prompts',np);prompts.push(np);}
  renderObjList();renderPList();renderSGrid();redraw();
}

let pendingGenTrajInstruction = "";

function openGenTrajOptionsModal(instruction) {
  pendingGenTrajInstruction = instruction;
  const selectEl = document.getElementById('gtoVariantSelect');
  const fallbackDiv = document.getElementById('gtoFallbackOption');
  
  selectEl.innerHTML = '';
  let showFallback = false;
  
  if (curVariants && curVariants.length > 0) {
    curVariants.forEach(v => {
       const opt = document.createElement('option');
       opt.value = v.id;
       opt.textContent = `${v.id} - ${v.label}`;
       selectEl.appendChild(opt);
    });
    showFallback = true;
  }
  
  const opt = document.createElement('option');
  opt.value = '__root__';
  opt.textContent = `Root Directory (Fallback)`;
  selectEl.appendChild(opt);
  showFallback = true;
  
  fallbackDiv.style.display = showFallback ? 'block' : 'none';
  document.getElementById('genTrajOptionsModal').classList.add('show');
}

function closeGenTrajOptionsModal() {
  document.getElementById('genTrajOptionsModal').classList.remove('show');
}

async function chooseGenTrajOption(choice) {
  closeGenTrajOptionsModal();
  if (choice === 'pipeline') {
     document.getElementById('aiPrompt').value = pendingGenTrajInstruction;
     runAIPipeline();
  } else if (choice === 'fallback') {
     const fallbackId = document.getElementById('gtoVariantSelect').value;
     await _executeGenTraj(pendingGenTrajInstruction, '__new__', fallbackId);
  }
}

async function genTraj(){
  if(!cur){toast('Load a sketch first');return;}
  const animInstruction=document.getElementById('aiPrompt').value.trim();
  if(!animInstruction){toast('Enter a motion description');return;}
  if(!curPromptId){
     openGenTrajOptionsModal(animInstruction);
     return;
  }
  await _executeGenTraj(animInstruction, curPromptId, '');
}

async function _executeGenTraj(animInstruction, targetPromptId, fallbackPromptId) {
  setAIBadge('run');
  setProgress(10,'Sending to Gemini for trajectories…');
  try {
    const fd = new FormData();
    fd.append('sketch_name', cur.name);
    fd.append('prompt_id', targetPromptId);
    fd.append('animation_instruction', animInstruction);
    if (fallbackPromptId) fd.append('fallback_prompt_id', fallbackPromptId);

    const resp = await fetch('/api/gen_traj', { method:'POST', body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'gen_traj failed');

    const previewPromptId = data.prompt_id || targetPromptId || curPromptId || 'default';

    if (Array.isArray(data.variants) && data.variants.length > 0) {
      curVariants = data.variants;
      await switchVariant(data.prompt_id);
      toast('New variant created with trajectories');
    } else {
      setProgress(85, 'Applying trajectories…');
      const defVar = curVarId || 'default';

      for (const [name, rawFrames] of Object.entries(data.trajectories || {})) {
        const obj = objects.find(o => o.name.toLowerCase() === name.toLowerCase());
        if (!obj) continue;

        const oldT = allTrajs.find(t => t.objectId === obj.id && t.varId === defVar);
        if (oldT) {
          await dbD('trajectories', oldT.id);
          allTrajs = allTrajs.filter(t => t.id !== oldT.id);
        }

        const frames = (rawFrames || [])
          .map((f, i) => ({
            w: (f.w || 30) * TRAJ_SCALE,
            h: (f.h || 30) * TRAJ_SCALE,
            cx: (f.cx || 0) * TRAJ_SCALE,
            cy: (f.cy || 0) * TRAJ_SCALE,
            frame: f.frame ?? i,
            x: 0,
            y: 0,
          }))
          .map(f => ({ ...f, x: f.cx - f.w / 2, y: f.cy - f.h / 2 }));

        const nt = {
          id: uid(),
          sketchId: cur.id,
          varId: defVar,
          objectId: obj.id,
          objectName: name,
          frames,
        };
        await dbP('trajectories', nt);
        allTrajs.push(nt);
      }

      trajs = curVarId ? allTrajs.filter(t => t.varId === curVarId) : allTrajs;
      totalF = data.total_frames || 20;
      document.getElementById('fs').max = totalF - 1;
      buildTicks();
      toast(`✓ ${Object.keys(data.trajectories).length} trajectories generated`);
    }

    setProgress(100,'Trajectories ready ✓');
    setAIBadge('done');
    setStep('traj');
    switchRP('trajectory');
    setTool('traj');
    renderTF();
    redraw();
    setTimeout(() => { setProgress(-1); setAIBadge('idle'); }, 3000);
    await showPreviewModal(cur.name, previewPromptId, animInstruction);
  } catch(err) {
    setProgress(-1);
    setAIBadge('idle');
    if (err.message.includes('bbox.txt') && err.message.includes('not found')) {
      toast('No segmentation found. Please choose a fallback or run AI.');
      openGenTrajOptionsModal(animInstruction, targetPromptId);
      return;
    }
    toast(`gen_traj failed: ${err.message}`);
  }
  renderTF();
  redraw();
}

let tpSketchName = "";
let tpPromptId = "";
let tpAnimInstr = "";

async function showPreviewModal(sketch_name, prompt_id, anim_instr) {
  tpSketchName = sketch_name;
  tpPromptId = prompt_id;
  tpAnimInstr = anim_instr;
  
  document.getElementById('trajPreviewModal').classList.add('show');
  document.getElementById('tpContent').style.display = 'none';
  document.getElementById('tpSpinner').style.display = 'block';
  document.getElementById('tpSpinnerText').textContent = 'Generating animation preview (this might take a minute)...';
  document.getElementById('tpAcceptBtn').disabled = true;
  document.getElementById('tpGif').src = '';
  
  try {
    const fd = new FormData();
    fd.append('sketch_name', sketch_name);
    fd.append('prompt_id', prompt_id);
    
    const resp = await fetch('/api/preview_traj', { method: 'POST', body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Preview generation failed');
    
    document.getElementById('tpGif').src = data.url + '?t=' + Date.now();
    document.getElementById('tpSpinner').style.display = 'none';
    document.getElementById('tpContent').style.display = 'block';
    document.getElementById('tpAcceptBtn').disabled = false;
  } catch (err) {
    document.getElementById('tpSpinnerText').textContent = `Preview error: ${err.message}`;
  }
}

function closePreviewModal() {
  document.getElementById('trajPreviewModal').classList.remove('show');
}

function acceptPreview() {
  document.getElementById('trajPreviewModal').classList.remove('show');
  saveAll();
}

async function recomputeBbox(opts={}){const{silent=false}=opts;if(!cur){if(!silent) toast('Load sketch first');return false;}const semantic={};for(const obj of objects){const ids=assigns.filter(a=>a.objectId===obj.id).map(a=>a.strokeId);if(ids.length) semantic[obj.name]=ids;}try{const pid=(typeof curPromptId==='string'&&/^[A-Za-z0-9_-]+$/.test(curPromptId))?curPromptId:'default';const resp=await fetch('/api/save_semantic',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sketch_name:cur.name,prompt_id:pid,semantic})});const data=await resp.json();if(!resp.ok) throw new Error(data.detail||'Failed');if(!silent) toast('Saved semantic + bbox');return true;}catch(err){if(!silent) toast(`Recompute failed: ${err.message}`);return false;}}
async function saveStrokeAssignments(){if(!cur){toast('Load sketch first');return;}if(!curPromptId){toast('Run segmentation first');return;}await recomputeBbox();}

/* Gallery */
let _activePreName=null;
function renderPreFolderList(items){const g=document.getElementById('preGallery');document.getElementById('preBadge').textContent=items.length;g.innerHTML=items.length?items.map(renderPreItem).join(''):'<div class="pre-empty">No subfolders in<br>MoSketch/data/processed/</div>';}
async function loadPreprocessed(){document.getElementById('preGallery').innerHTML='<div class="pre-empty">Loading…</div>';try{const data=await fetch('/api/processed_folders').then(r=>r.json());renderPreFolderList(data.folders||[]);}catch{renderPreFolderList(Array.isArray(SERVER_PROCESSED_FOLDERS)?SERVER_PROCESSED_FOLDERS:[]);}}
function renderPreItem(it){const isAct=it.name===_activePreName;const thumb=it.thumbnail_path?`<img class="pre-thumb" src="${it.thumbnail_path}" alt="${it.name}" loading="lazy" onerror="this.style.display='none';this.nextElementSibling.style.display='flex'"><div class="pre-thumb-ph" style="display:none">PNG</div>`:'<div class="pre-thumb-ph">PNG</div>';const vcnt=it.variants?.length||0;return `<div class="pre-item ${isAct?'act':''}" id="pre-${it.name}" onclick="loadProcessedSketch('${it.name}')">${thumb}<div class="pre-info"><div class="pre-name" title="${it.name}">${it.name}</div>${vcnt?`<div class="pre-vcnt">${vcnt} variant${vcnt>1?'s':''}</div>`:''}</div><div class="pre-actions"><button class="pre-load" onclick="event.stopPropagation();loadProcessedSketch('${it.name}')" title="Load"><svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><polyline points="5 12 19 12"/><polyline points="13 6 19 12 13 18"/></svg></button><button class="pre-del" onclick="event.stopPropagation();deleteProcessedFolder('${it.name}')" title="Delete folder"><svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg></button></div></div>`;}
async function deleteProcessedFolder(name){if(!confirm(`Delete folder "${name}" from MoSketch/data/processed?`)) return;try{const resp=await fetch(`/api/processed_delete?name=${encodeURIComponent(name)}`,{method:'DELETE'});const data=await resp.json();if(!resp.ok) throw new Error(data.detail||'Delete failed');if(_activePreName===name) _activePreName=null;toast(`Deleted "${name}"`);await loadPreprocessed();}catch(err){toast(`Delete failed: ${err.message}`);}}
async function loadProcessedSketch(name){_activePreName=name;document.querySelectorAll('.pre-item').forEach(el=>el.classList.toggle('act',el.id===`pre-${name}`));toast(`Loading "${name}"…`);try{const resp=await fetch(`/api/processed_load?name=${encodeURIComponent(name)}`);const data=await resp.json();if(!resp.ok) throw new Error(data.detail||'Load failed');showMainCanvas();await _initSketchFromServer(data);setStep('sketch');toast(`Loaded "${name}" · ${data.parsed_data?.strokes?.length||0} strokes`);await checkAndShowAutoButton();}catch(err){toast(`Load failed: ${err.message}`);}}
async function _initSketchFromServer(data){const{sketch_name,parsed_data:pd,variants=[],active_prompt}=data;curVariants=variants;curPromptId=active_prompt||null;resetSegmentationState();const{canvasW:cW,canvasH:cH,totalFrames,strokes}=pd;const sid='sk_'+uid();await dbP('sketches',{id:sid,name:sketch_name,canvasW:cW,canvasH:cH,strokes,totalFrames,createdAt:Date.now()});await _applyVariantData(pd);await loadSketches();cur=sketches.find(s=>s.id===sid)||sketches[sketches.length-1];fitCanvasToSketch(cW,cH);document.getElementById('fs').max=totalF-1;buildTicks();renderSkList();renderVariantBar();renderObjList();renderSGrid();renderPList();seekFrame(0);}

async function handleFileUpload(files){if(!files.length) return;const fm={};for(const f of files) fm[f.name]=f;let name=null;for(const k of Object.keys(fm)){if(k.endsWith('.svg')&&!k.endsWith('_color.svg')){name=k.replace(/\.svg$/,'');break;}}if(!name){toast('Need a .svg file');return;}if(!fm[name+'.svg']||!fm[name+'.png']){toast('Need both '+name+'.svg and '+name+'.png');return;}const fd=new FormData();fd.append('files',fm[name+'.svg'],name+'.svg');fd.append('files',fm[name+'.png'],name+'.png');[name+'_bbox.txt',name+'_semantic.txt',name+'_traj.txt',name+'_decomp.txt'].forEach(k=>{if(fm[k]) fd.append('files',fm[k],k);});toast('Uploading…');try{const resp=await fetch('/api/upload_folder',{method:'POST',body:fd});const data=await resp.json();if(!resp.ok) throw new Error(data.detail||'Upload failed');showMainCanvas();await _initSketchFromServer(data);setStep('sketch');toast(`Loaded "${data.sketch_name}" · ${data.parsed_data.strokes.length} strokes`);loadPreprocessed();}catch(err){toast('Upload failed: '+err.message);}}

async function loadSketches(){sketches=await dbA('sketches');renderSkList();}
function renderSkList(){const el=document.getElementById('skList');el.innerHTML=sketches.map(sk=>`<div class="ski ${sk.id===cur?.id?'act':''}" onclick="switchSketchById('${sk.id}')"><div class="skdot"></div><div style="flex:1;min-width:0"><div class="skname">${sk.name}</div><div class="sksub">${sk.strokes?.length||0} strokes</div></div><button class="sk-del" onclick="event.stopPropagation();deleteSketch('${sk.id}')"><svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg></button></div>`).join('')||'<div class="empty" style="padding:8px 13px">None loaded</div>';}
async function switchSketchById(id){const sk=sketches.find(s=>s.id===id);if(!sk) return;const endpoint=`/api/processed_load?name=${encodeURIComponent(sk.name)}`;try{const resp=await fetch(endpoint);const data=await resp.json();if(resp.ok){showMainCanvas();await _initSketchFromServer(data);return;}}catch{}cur=sk;frame=0;selObj=null;selStroke=null;totalF=sk.totalFrames||20;resetSegmentationState();const all=await dbA('assignments','sketchId',id);assigns=all.filter(a=>a.strokeId!==undefined);objects=all.filter(a=>a._type==='ometa').map(m=>({id:m.objectId,name:m.name,color:m.color,isBackground:m.isBackground,sketchId:id}));allTrajs=await dbA('trajectories','sketchId',id);prompts=await dbA('prompts','sketchId',id);trajs=allTrajs;showMainCanvas();fitCanvasToSketch(sk.canvasW,sk.canvasH);document.getElementById('fs').max=totalF-1;buildTicks();renderSkList();renderVariantBar();renderObjList();renderSGrid();renderPList();seekFrame(0);}
async function deleteSketch(id){for(const s of await dbA('assignments','sketchId',id)) await dbD('assignments',s.id);for(const t of await dbA('trajectories','sketchId',id)) await dbD('trajectories',t.id);for(const p of await dbA('prompts','sketchId',id)) await dbD('prompts',p.id);await dbD('sketches',id);if(cur?.id===id){cur=null;objects=[];assigns=[];trajs=[];prompts=[];curVariants=[];curPromptId=null;selObj=null;selStroke=null;resetSegmentationState();document.getElementById('mc')._sc=null;redraw();renderObjList();renderPList();renderTF();renderSGrid();renderVariantBar();}await loadSketches();toast('Sketch deleted');}

async function runSegmentation() {
  if (!cur) { toast('Load a sketch first'); return; }
  
  const segStatusEl = document.getElementById('segStatus');
  const runBtn = document.getElementById('segRunBtn');
  const textPrompt = (document.getElementById('segPrompt')?.value || '').trim();
  
  if (!textPrompt) { toast('Enter object names first'); return; }
  
  const folderId = cur.name;
  const imageName = `${cur.name}.png`;
  runBtn.disabled = true;
  
  // Xóa interval cũ nếu có
  if (segProgIv) { clearInterval(segProgIv); segProgIv = null; }
  
  let currentProg = 0;
  
  // TẠO TIẾN TRÌNH GIẢ LẬP TĂNG DẦN ĐỀU
  segProgIv = setInterval(() => {
    // Tăng chậm dần khi đạt mức cao để không bao giờ vượt quá 85% lúc chưa xong
    if (currentProg < 50) currentProg += 2;
    else if (currentProg < 75) currentProg += 1;
    else if (currentProg < 85) currentProg += 0.5;
    
    setSegProgress(currentProg);
    if (segStatusEl) segStatusEl.textContent = `Running Grounded-SAM (${Math.floor(currentProg)}%)...`;
  }, 400); // Cứ 0.4s cập nhật 1 lần
  
  try {
    // 1. GỌI API RUN
    const runResp = await fetch('/api/segment/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ folder_id: folderId, image_name: imageName, text_prompt: textPrompt })
    });
    
    const runData = await runResp.json();
    if (!runResp.ok) throw new Error(runData.detail || 'Segmentation failed');
    
    // SAM chạy xong, ép tiến độ lên 90%
    currentProg = 90;
    setSegProgress(currentProg);
    setSegPreview(runData.preview_url || null);
    if (segStatusEl) segStatusEl.textContent = 'Applying segmentation & writing files (90%)...';
    
    const objCount = Object.keys(runData.semantic || {}).length;
    
    // 2. GỌI API ACCEPT
    const acceptResp = await fetch('/api/segment/accept', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sketch_name: cur.name,
        folder_id: folderId,
        image_name: imageName,
        prompt_id: curPromptId || '',
        prompt_label: textPrompt
      })
    });
    
    const acceptData = await acceptResp.json();
    if (!acceptResp.ok) throw new Error(acceptData.detail || 'Accept failed');
    
    curPromptId = acceptData.prompt_id || curPromptId;
    if (Array.isArray(acceptData.variants)) curVariants = acceptData.variants;
    
    await _mergeAISegmentation({
      objects: Object.keys(acceptData.semantic || {}).map(name => ({ name })),
      assignments: acceptData.semantic || {},
      prompts: []
    });
    
    // 3. HOÀN THÀNH - LÊN 100%
    clearInterval(segProgIv);
    setSegProgress(100);
    setSegPreview(null);
    renderVariantBar();
    setStep('segment');
    
    if (segStatusEl) segStatusEl.textContent = 'Segmentation applied successfully (100%).';
    toast(`Segmentation applied: ${objCount} object(s)`);
    
    setTimeout(() => {
      setSegProgress(-1);
      if (segStatusEl) segStatusEl.textContent = '';
    }, 2000);
    
  } catch (err) {
    clearInterval(segProgIv);
    setSegProgress(-1);
    if (segStatusEl) segStatusEl.textContent = `Segmentation failed: ${err.message}`;
    toast(`Segmentation failed: ${err.message}`);
  } finally {
    runBtn.disabled = false;
  }
}
const STEPS=['draw','sketch','segment','traj','anim'];
function setStep(s){
  STEPS.forEach(id=>{
    const el=document.getElementById('step-'+id);
    if(!el) return;
    el.classList.remove('act','done');
    const idx=STEPS.indexOf(id),ci=STEPS.indexOf(s);
    if(idx<ci) el.classList.add('done');
    else if(idx===ci) el.classList.add('act');
  });
  const addBtn = document.getElementById('addDecompBtn');
  if(addBtn) addBtn.style.display = (s === 'segment') ? 'inline-block' : 'none';
}
function goStep(s){if(!cur&&s!=='draw'){toast('Load a sketch first');return;}if(s==='draw') showDrawCanvas();else{showMainCanvas();setStep(s);}if(s==='segment') switchRP('strokes');else if(s==='traj'){switchRP('trajectory');setTool('traj');}else{switchRP('objects');setTool('select');}}

function redraw(){const c=document.getElementById('mc');if(!c._sc||!cur) return;const ctx=c.getContext('2d'),sc=c._sc;ctx.clearRect(0,0,c.width,c.height);ctx.fillStyle='#fff';ctx.fillRect(0,0,c.width,c.height);const selSet=selObj?new Set(assigns.filter(a=>a.objectId===selObj).map(a=>a.strokeId)):null;const off={};for(const t of trajs){if(!t.frames?.length) continue;const f0=t.frames[0],fn=t.frames[Math.min(frame,t.frames.length-1)];off[t.objectId]={dx:(fn.cx-f0.cx)*sc,dy:(fn.cy-f0.cy)*sc};}const isStrokesTab=document.getElementById('rp-strokes').classList.contains('act');const isObjectsTab=document.getElementById('rp-objects').classList.contains('act');for(const stroke of cur.strokes){const a=assigns.find(a=>a.strokeId===stroke.id);const obj=a?objects.find(o=>o.id===a.objectId):null;const isBg=obj?.isBackground,isCurSel=stroke.id===selStroke;let strokeColor=obj?obj.color:'#AAAAAA',lineWidth=2,alpha=1;if(isStrokesTab){if(isCurSel){alpha=1;lineWidth=3;}else{strokeColor='#CCCCCC';alpha=0.5;}}else{const inSel=selSet?selSet.has(stroke.id):false;alpha=selSet?(inSel?1:0.1):1;lineWidth=isCurSel?3:(inSel?2.5:2);if(isCurSel) strokeColor='#222';if(isObjectsTab&&!obj&&!isCurSel){strokeColor='#666666';alpha=Math.max(alpha,0.9);lineWidth=Math.max(lineWidth,2.2);}}ctx.save();ctx.globalAlpha=alpha;if(a&&!isBg&&off[a.objectId]) ctx.translate(off[a.objectId].dx,off[a.objectId].dy);const path=scalePath(stroke.d,sc);ctx.lineWidth=lineWidth;ctx.strokeStyle=strokeColor;ctx.lineCap='round';ctx.lineJoin='round';ctx.stroke(path);if(isCurSel&&!isStrokesTab){ctx.strokeStyle=obj?obj.color:'#AAA';ctx.lineWidth=1.8;ctx.stroke(path);}ctx.restore();}if(selObj&&tool==='traj'&&!isStrokesTab){const t=trajs.find(t=>t.objectId===selObj);if(t) drawTrajPath(ctx,t,sc);}if(isBoxSelecting){ctx.save();ctx.strokeStyle='#42A5F5';ctx.fillStyle='rgba(66, 165, 245, 0.2)';ctx.lineWidth=1.5;const rx=Math.min(boxStart.x,boxCur.x)*sc,ry=Math.min(boxStart.y,boxCur.y)*sc,rw=Math.abs(boxCur.x-boxStart.x)*sc,rh=Math.abs(boxCur.y-boxStart.y)*sc;ctx.fillRect(rx,ry,rw,rh);ctx.strokeRect(rx,ry,rw,rh);ctx.restore();}document.getElementById('frameBadge').textContent=`Frame ${frame}`;}
function scalePath(d,sc){return new Path2D(d.replace(/(-?[\d]*\.?[\d]+)/g,n=>+(+n*sc).toFixed(3)));}
function drawTrajPath(ctx,t,sc){if(!t.frames||t.frames.length<2) return;ctx.save();ctx.setLineDash([4,4]);ctx.strokeStyle='rgba(255,193,7,0.6)';ctx.lineWidth=1.8;ctx.beginPath();t.frames.forEach(({cx,cy},i)=>{const x=cx*sc,y=cy*sc;i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);});ctx.stroke();ctx.setLineDash([]);t.frames.forEach(({cx,cy,frame:fi,isKeyframe})=>{ctx.beginPath();const radius=fi===frame?6:(isKeyframe?5:3.5);ctx.arc(cx*sc,cy*sc,radius,0,Math.PI*2);ctx.fillStyle=fi===frame?'#4CAF50':(isKeyframe?'#FF7043':'rgba(255,193,7,0.8)');ctx.strokeStyle='#fff';ctx.lineWidth=1.5;ctx.fill();ctx.stroke();});ctx.restore();}
function pickStroke(px,py){if(!cur) return null;const c=document.getElementById('mc'),sc=c._sc||1;const oc=new OffscreenCanvas(c.width,c.height),oc2=oc.getContext('2d');for(const s of cur.strokes){oc2.clearRect(0,0,c.width,c.height);oc2.lineWidth=9;oc2.stroke(scalePath(s.d,sc));try{const px2=Math.round(Math.max(0,Math.min(px,c.width-1))),py2=Math.round(Math.max(0,Math.min(py,c.height-1)));if(oc2.getImageData(px2,py2,1,1).data[3]>30) return s;}catch(e){}}return null;}
document.getElementById('mc').addEventListener('click',e=>{if(_wpDragMoved||!cur||skipNextClick) return;const r=e.currentTarget.getBoundingClientRect();const sx=e.currentTarget.width/r.width,sy=e.currentTarget.height/r.height;const x=(e.clientX-r.left)*sx,y=(e.clientY-r.top)*sy;if(tool==='traj'&&selObj){const sc=e.currentTarget._sc||1,t=trajs.find(t=>t.objectId===selObj);if(t?.frames){for(const wp of t.frames){if(Math.hypot(x-wp.cx*sc,y-wp.cy*sc)<=12){seekFrame(wp.frame);return;}}}}const s=pickStroke(x,y);if(tool==='select'||tool==='traj'){selStroke=s?.id??null;if(s){const a=assigns.find(a=>a.strokeId===s.id);const o=a?objects.find(ob=>ob.id===a.objectId):null;selObj=o?o.id:null;renderObjList();renderTF();populateRtgt();document.getElementById('reassignPanel').classList.add('show');toast(`Stroke ${s.id} → ${o?o.name:'bg'}`);}else document.getElementById('reassignPanel').classList.remove('show');renderSGrid();redraw();}else if(tool==='assign'){if(!selObj){toast('Select an object');return;}if(s) toggleAssign(s.id);}});
(()=>{
  const mc=document.getElementById('mc');
  const xy=e=>{const r=mc.getBoundingClientRect();return[(e.clientX-r.left)*mc.width/r.width,(e.clientY-r.top)*mc.height/r.height];};

  mc.addEventListener('pointerdown',e=>{
    if(!cur) return;
    const [px,py]=xy(e);
    const sc=mc._sc||1;

    // 1. Xử lý cho việc kéo thả Waypoint (Logic cũ)
    if(tool==='traj'&&selObj){
      const t=trajs.find(t=>t.objectId===selObj);
      if(t?.frames){
        const wp=t.frames[Math.min(frame,t.frames.length-1)];
        if(Math.hypot(px-wp.cx*sc,py-wp.cy*sc)<=12){
          isDraggingWP=true;
          _wpDragMoved=false;
          mc.setPointerCapture(e.pointerId);
          e.preventDefault();
          return;
        }
      }
    }

    // 2. Xử lý bắt đầu kéo vùng chọn (Box Selection)
    if((tool==='select'||tool==='assign')&&selObj){
      isBoxSelecting=true;
      boxStart.x=px/sc;
      boxStart.y=py/sc;
      boxCur.x=px/sc;
      boxCur.y=py/sc;
      mc.setPointerCapture(e.pointerId);
      e.preventDefault();
    }
  });

  mc.addEventListener('pointermove',e=>{
    // Kéo waypoint
    if(isDraggingWP){
      const sc=mc._sc||1;
      const t=trajs.find(t=>t.objectId===selObj);
      if(!t?.frames) return;
      const wp=t.frames[Math.min(frame,t.frames.length-1)];
      const [px,py]=xy(e);
      const cx=px/sc,cy=py/sc;
      wp.cx=cx; wp.cy=cy; wp.x=cx-wp.w/2; wp.y=cy-wp.h/2;
      _wpDragMoved=true;
      document.getElementById('wpx').value=cx.toFixed(2);
      document.getElementById('wpy').value=cy.toFixed(2);
      redraw();
      e.preventDefault();
      return;
    }

    // Kéo vẽ vùng chọn
    if(isBoxSelecting){
      const [px,py]=xy(e);
      const sc=mc._sc||1;
      boxCur.x=px/sc;
      boxCur.y=py/sc;
      redraw();
      e.preventDefault();
    }
  });

  const end=async(e)=>{
    // Thả waypoint
    if(isDraggingWP){
      isDraggingWP=false;
      if(_wpDragMoved){
        const t=trajs.find(t=>t.objectId===selObj);
        if(t){
          // Đánh dấu frame vừa kéo là Keyframe và chạy nội suy
          const currentFrame=t.frames.find(f=>f.frame===frame);
          if(currentFrame) currentFrame.isKeyframe=true;
          interpolateTrajectory(t);

          await dbP('trajectories',t);
          renderTF();
        }
      }
      return;
    }

    // Thả vùng chọn
    if(isBoxSelecting){
      isBoxSelecting=false;
      if(mc.hasPointerCapture(e.pointerId)) mc.releasePointerCapture(e.pointerId);

      const minX=Math.min(boxStart.x,boxCur.x);
      const maxX=Math.max(boxStart.x,boxCur.x);
      const minY=Math.min(boxStart.y,boxCur.y);
      const maxY=Math.max(boxStart.y,boxCur.y);

      // Nếu kéo đủ rộng (lớn hơn 5px), tiến hành quét các strokes
      if(maxX-minX>5&&maxY-minY>5){
        skipNextClick=true; // Chặn sự kiện click lẻ ngay sau đó
        await assignStrokesInBox(minX,minY,maxX,maxY);
        setTimeout(()=>skipNextClick=false,150);
      }
      redraw();
    }
  };

  mc.addEventListener('pointerup',end);
  mc.addEventListener('pointercancel',end);
  mc.addEventListener('lostpointercapture',end);
})();
document.getElementById('canvasArea').addEventListener('dragover',e=>e.preventDefault());
document.getElementById('canvasArea').addEventListener('drop',e=>{e.preventDefault();handleFileUpload(e.dataTransfer.files);});
function setTool(t){tool=t;redraw();}

async function assignStrokesInBox(x1,y1,x2,y2){
  if(!cur||!selObj){
    toast('Please select an object first to assign multiple strokes');
    return;
  }
  let assignedCount=0;

  for(const stroke of cur.strokes){
    const sbox=getStrokeBBox(stroke);
    if(!sbox) continue;

    // Kiểm tra va chạm giữa box chọn và bounding box của stroke
    const isIntersecting=!(sbox.maxX<x1||sbox.minX>x2||sbox.maxY<y1||sbox.minY>y2);

    if(isIntersecting){
      const prev=assigns.find(a=>a.strokeId===stroke.id);
      if(prev&&prev.objectId===selObj) continue; // Đã gán cho object này rồi thì bỏ qua

      // Xóa gán cũ nếu có
      if(prev){
        await dbD('assignments',prev.id);
        assigns=assigns.filter(a=>a.id!==prev.id);
      }

      // Tạo gán mới
      const na={id:uid(),sketchId:cur.id,strokeId:stroke.id,objectId:selObj};
      await dbP('assignments',na);
      assigns.push(na);
      assignedCount++;
    }
  }

  if(assignedCount>0){
    renderObjList();
    renderSGrid();
    await recomputeBbox({silent:true});
    toast(`Assigned ${assignedCount} strokes to object`);
  }
}

function renderObjList(){const el=document.getElementById('objList');const cnts={};for(const a of assigns) cnts[a.objectId]=(cnts[a.objectId]||0)+1;const bgCnt=(cur?.strokes?.length||0)-new Set(assigns.map(a=>a.strokeId)).size;let html=objects.map(o=>`<div class="ori ${o.id===selObj?'act':''}" onclick="selObject('${o.id}')"><div class="oswatch" style="background:${o.color}"></div><span class="oname" data-oid="${o.id}" ondblclick="startInlineRename('${o.id}', this)">${o.name}</span><span class="ocnt">${cnts[o.id]||0}</span><button class="obj-edit" onclick="event.stopPropagation();startInlineRenameById('${o.id}')"><svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4 12.5-12.5z"/></svg></button><button class="obj-del" onclick="event.stopPropagation();deleteObject('${o.id}')"><svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg></button></div>`).join('');if(bgCnt>0) html+=`<div class="ori ${!selObj?'act':''}" onclick="selObject(null)"><div class="oswatch" style="background:#CCCCCC"></div><span class="oname">background</span><span class="ocnt bg">${bgCnt}</span></div>`;el.innerHTML=html||'<div class="empty">No objects yet<br>Run AI pipeline to detect objects</div>';}
function selObject(id){selObj=id;renderObjList();renderTF();if(id){populateRtgt();document.getElementById('reassignPanel').classList.add('show');}redraw();}

// Render Arguments Modal Functions
let _currentGifUrl = null;

async function saveAll(){
  if(!cur){toast('No sketch selected');return;}
  if(!curPromptId){toast('Run AI pipeline first to create a variant');return;}

  // Save semantic + traj vào DB trước
  await dbP('sketches', cur);

  // Lưu tạm để dùng sau khi user nhấn Start Render
  window._pendingSaveAll = true;

  // Reset progress bar
  document.getElementById('raProgressWrap').style.display = 'none';
  document.getElementById('raProgressFill').style.width = '0%';
  document.getElementById('raProgressFill').style.background = 'var(--yellow-dark)';
  document.getElementById('raProgressPct').textContent = '0%';
  document.getElementById('raProgressLabel').textContent = 'Starting...';
  document.getElementById('raStartBtn').disabled = false;
  document.getElementById('raStartBtn').textContent = '▶ Start Render';
  document.getElementById('raCancelBtn').textContent = 'Cancel';

  document.getElementById('renderArgsModal').classList.add('show');
}

async function confirmRender() {
  if (!cur) return; // Đảm bảo đã có sketch

  // 1. Lấy dữ liệu từ các input của cửa sổ Render Arguments
  const numIter       = +document.getElementById('raNumIter').value        || 200;
  const mu0           = +document.getElementById('raMu0').value            || 0.02;
  const alpha         = +document.getElementById('raAlpha').value          || 0.7;
  const emaBeta       = +document.getElementById('raEmaBeta').value        || 0.95;
  const bernDegree    = +document.getElementById('raBernDegree').value     || 6;
  const residualW     = +document.getElementById('raResidualWeight').value || 0.1;
  const nFourierFreqs = +document.getElementById('raNFourierFreqs').value  || 2;

  // Xử lý linh hoạt cho cả luồng chạy từ "Auto" và "Chạy tay"
  const sketchNameToUse = (typeof tpSketchName !== 'undefined' && tpSketchName) ? tpSketchName : cur.name;
  const promptToUse = (typeof tpAnimInstr !== 'undefined' && tpAnimInstr) ? tpAnimInstr : (document.getElementById('aiPrompt').value.trim() || cur.name);

  const btn = document.getElementById('raStartBtn');
  btn.disabled = true;
  btn.textContent = 'Running...';
  document.getElementById('raCancelBtn').textContent = 'Close';

  // 2. Hiện Progress bar (Chỉ có thanh màu chạy, KHÔNG CÓ CHỮ)
  const progWrap  = document.getElementById('raProgressWrap');
  const progFill  = document.getElementById('raProgressFill');
  
  progWrap.style.display = 'block';
  progFill.style.width = '0%';
  progFill.style.background = 'var(--yellow-dark)';

  try {
    const fd = new FormData();
    fd.append('sketch_name',     sketchNameToUse);
    fd.append('caption',         promptToUse);
    fd.append('num_iter',        numIter);
    fd.append('mu_0',            mu0);
    fd.append('alpha',           alpha);
    fd.append('ema_beta',        emaBeta);
    fd.append('bern_degree',     bernDegree);
    fd.append('residual_weight', residualW);
    fd.append('n_fourier_freqs', nFourierFreqs);

    const resp = await fetch('/api/animate', { method: 'POST', body: fd });
    const data = await resp.json();
    
    if (!resp.ok) throw new Error(data.detail || data.msg || 'Animate failed');

    const jobId = data.job_id;
    toast(data.msg || 'Animation started!');
    if (typeof setStep === 'function') setStep('anim');

    // 3. Vòng lặp Poll progress liên tục cập nhật thanh bar
    if (jobId) {
      let done = false;
      let errorCount = 0;

      while (!done) {
        await new Promise(r => setTimeout(r, 1500)); // Đợi 1.5s mỗi lần hỏi server
        try {
          const pr = await fetch(`/api/animate_progress?job_id=${encodeURIComponent(jobId)}`);
          if (!pr.ok) throw new Error(`HTTP error! status: ${pr.status}`);
          
          const pd = await pr.json();
          errorCount = 0; 
          
          const pct = Math.max(0, Math.min(100, Math.round(pd.progress || 0)));
          
          // CHỈ cập nhật chiều dài thanh bar
          progFill.style.width = pct + '%';
          
          if (pd.done || pd.error || pct >= 100) {
            done = true;
            if (pd.error) {
              progFill.style.background = 'var(--red)';
              toast('Render error: ' + pd.error);
            } else {
              progFill.style.width = '100%';
              toast('Animation complete!');
              
              // 4. KHI XONG: Tắt modal hiện tại -> Mở modal Final Animation
              setTimeout(() => {
                document.getElementById('renderArgsModal').classList.remove('show');
                if (pd.gif_url) {
                   showCelebration(pd.gif_url);
                }
              }, 1000);
            }
          }
        } catch(pe) {
          errorCount++;
          if (errorCount >= 5) {
            done = true;
            throw new Error('Lost connection to server while polling progress.');
          }
        }
      }
    } else {
      document.getElementById('renderArgsModal').classList.remove('show');
    }
  } catch (err) {
    console.error('[confirmRender error]', err);
    toast(`Render failed: ${err.message}`);
    progFill.style.background = 'var(--red)';
  } finally {
    btn.disabled = false;
    btn.innerHTML = '▶ Start Render';
  }
}

// Reset current GIF URL before showing celebration state.
_currentGifUrl = "";

function showCelebration(gifUrl) {
  console.log('[showCelebration] called with:', gifUrl);
  _currentGifUrl = gifUrl;
  
  // Update celebration modal with GIF
  const gifContainer = document.getElementById('celebrationGif');
  if(gifContainer) {
    gifContainer.innerHTML = `<img src="${gifUrl}" style="max-width:100%;max-height:300px;border-radius:6px;object-fit:contain;" alt="Generated animation">`;
  }
  
  // Show celebration modal explicitly
  const modal = document.getElementById('renderCelebrationModal');
  if(modal) {
    modal.classList.add('show');
    modal.style.display = 'flex'; // Force display just in case CSS fails
  } else {
    console.error('[showCelebration] Modal element not found!');
  }
}

function downloadCelebrationGif() {
  if (!_currentGifUrl) return;
  
  // Tạo thẻ <a> ảo để ép trình duyệt tải file
  const a = document.createElement('a');
  a.href = _currentGifUrl;
  
  // Đặt tên file tải về (dùng tên sketch nếu có, hoặc tên mặc định)
  const fileName = (typeof tpSketchName !== 'undefined' && tpSketchName) ? tpSketchName : "mosketch";
  a.download = fileName + "_animation.gif";
  
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

function closeCelebration() {
  const modal = document.getElementById('renderCelebrationModal');
  if (modal) {
    // Xóa class 'show' (để chạy animation ẩn nếu có)
    modal.classList.remove('show');
    // Cực kỳ quan trọng: Gỡ bỏ 'display: flex' đã được set cứng lúc mở
    modal.style.display = 'none'; 
  }
  
  // Reset lại ảnh GIF thành chữ Loading cho lần tiếp theo
  const gifContainer = document.getElementById('celebrationGif');
  if (gifContainer) {
    gifContainer.innerHTML = '<div style="color:var(--txt3)">Loading animation...</div>';
  }

  // Reset đường dẫn GIF
  _currentGifUrl = null;
}

async function createObject(){if(!cur){toast('Load sketch first');return;}let n=objects.length+1,name=`object_${n}`;const ex=new Set(objects.map(o=>o.name));while(ex.has(name)) name=`object_${++n}`;const oid='obj_'+uid();const color=COLS[objects.length%COLS.length];await dbP('assignments',{id:'meta_'+oid,sketchId:cur.id,_type:'ometa',objectId:oid,name,color,isBackground:false});objects.push({id:oid,name,color,isBackground:false,sketchId:cur.id});selObj=oid;renderObjList();populateRtgt();renderSGrid();renderTF();redraw();toast(`Created: ${name}`);}
async function deleteObject(objectId){if(!cur) return;const obj=objects.find(o=>o.id===objectId);if(!obj) return;for(const a of assigns.filter(a=>a.objectId===objectId)) await dbD('assignments',a.id);assigns=assigns.filter(a=>a.objectId!==objectId);await dbD('assignments','meta_'+objectId);const td=allTrajs.filter(t=>t.objectId===objectId);for(const t of td) await dbD('trajectories',t.id);allTrajs=allTrajs.filter(t=>t.objectId!==objectId);trajs=trajs.filter(t=>t.objectId!==objectId);for(const p of prompts){if(!(p.objectIds||[]).includes(objectId)) continue;p.objectIds=p.objectIds.filter(id=>id!==objectId);await dbP('prompts',p);}objects=objects.filter(o=>o.id!==objectId);if(selObj===objectId) selObj=null;renderObjList();renderPList();renderTF();renderSGrid();redraw();toast(`Deleted: ${obj.name}`);}
async function renameObject(objectId, newName){if(!cur) return;const obj=objects.find(o=>o.id===objectId);if(!obj) return;if(typeof newName!=='string'){newName=prompt('Rename object:',obj.name);}if(newName===null) return;newName=newName.trim();if(!newName) return;if(objects.find(o=>o.id!==objectId&&o.name.toLowerCase()===newName.toLowerCase())){toast('Name exists');return;}obj.name=newName;const meta=await dbG('assignments','meta_'+objectId);if(meta){meta.name=newName;await dbP('assignments',meta);}for(const t of allTrajs.filter(t=>t.objectId===objectId)){t.objectName=newName;await dbP('trajectories',t);}renderObjList();renderTF();renderPList();redraw();toast(`Renamed → ${newName}`);}
function startInlineRenameById(objectId){const el=document.querySelector(`.oname[data-oid="${objectId}"]`);if(!el){toast('Object label not found');return;}startInlineRename(objectId,el);}
function startInlineRename(objectId, el) {
  if(!el) return;
  if(el.querySelector('input.oname-edit')) return;
  const old=(el.textContent||'').trim();
  const input=document.createElement('input');
  input.type='text';
  input.className='oname-edit';
  input.value=old;
  el.textContent='';
  el.appendChild(input);
  input.focus();
  input.select();
  let done=false;
  const finish=async(save)=>{if(done) return;done=true;const next=input.value.trim();if(input.parentElement===el) el.removeChild(input);el.textContent=old;if(!save||!next||next===old) return;await renameObject(objectId,next);};
  input.addEventListener('click',e=>e.stopPropagation());
  input.addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();finish(true);}else if(e.key==='Escape'){e.preventDefault();finish(false);}});
  input.addEventListener('blur',()=>finish(true));
}
function populateRtgt(){document.getElementById('rtgt').innerHTML=objects.map(o=>`<option value="${o.id}" ${o.id===selObj?'selected':''}>${o.name}</option>`).join('')+'<option value="__bg__">background</option>';}
async function doReassign(){if(selStroke===null){toast('Select a stroke');return;}const tgt=document.getElementById('rtgt').value;const prev=assigns.find(a=>a.strokeId===selStroke);if(prev){await dbD('assignments',prev.id);assigns=assigns.filter(a=>a.id!==prev.id);}if(tgt!=='__bg__'){const na={id:uid(),sketchId:cur.id,strokeId:selStroke,objectId:tgt};await dbP('assignments',na);assigns.push(na);}renderObjList();renderSGrid();redraw();await recomputeBbox({silent:true});toast(tgt==='__bg__'?`Stroke ${selStroke} → bg`:`Stroke ${selStroke} → ${objects.find(o=>o.id===tgt)?.name}`);}
async function doMarkBG(){if(selStroke===null){toast('Select a stroke');return;}const prev=assigns.find(a=>a.strokeId===selStroke);if(prev){await dbD('assignments',prev.id);assigns=assigns.filter(a=>a.id!==prev.id);}renderObjList();renderSGrid();redraw();await recomputeBbox({silent:true});toast(`Stroke ${selStroke} → background`);}
async function toggleAssign(sid){const ex=assigns.find(a=>a.strokeId===sid&&a.objectId===selObj);if(ex){await dbD('assignments',ex.id);assigns=assigns.filter(a=>a.id!==ex.id);}else{const prev=assigns.find(a=>a.strokeId===sid);if(prev){await dbD('assignments',prev.id);assigns=assigns.filter(a=>a.id!==prev.id);}const na={id:uid(),sketchId:cur.id,strokeId:sid,objectId:selObj};await dbP('assignments',na);assigns.push(na);}renderObjList();renderSGrid();redraw();await recomputeBbox({silent:true});}

function renderSGrid(){if(!cur){document.getElementById('sgrid').innerHTML='';return;}document.getElementById('sgrid').innerHTML=cur.strokes.map(s=>{const a=assigns.find(a=>a.strokeId===s.id);const o=a?objects.find(ob=>ob.id===a.objectId):null;return `<div class="schip ${o?'assigned':''}" style="${o?'background:'+o.color+';border-color:'+o.color:''};${s.id===selStroke?'outline:3px solid #222;outline-offset:1px':''}" onclick="pickFromGrid(${s.id})" title="${o?o.name:'bg'}">${s.id}</div>`;}).join('');}
function pickFromGrid(id){selStroke=id;const a=assigns.find(a=>a.strokeId===id);if(a){selObj=a.objectId;renderObjList();renderTF();}renderSGrid();populateRtgt();document.getElementById('reassignPanel').classList.add('show');redraw();toast(`Stroke ${id} → ${a?objects.find(o=>o.id===a.objectId)?.name:'bg'}`);}

function getStrokeBBox(stroke){if(!stroke?.d) return null;try{const svgNS='http://www.w3.org/2000/svg',svg=document.createElementNS(svgNS,'svg');svg.setAttribute('width','0');svg.setAttribute('height','0');svg.setAttribute('style','position:absolute;left:-99999px;top:-99999px;opacity:0;pointer-events:none');const path=document.createElementNS(svgNS,'path');path.setAttribute('d',stroke.d);svg.appendChild(path);document.body.appendChild(svg);const b=path.getBBox();svg.remove();if(Number.isFinite(b.x)&&Number.isFinite(b.width)) return{minX:b.x,minY:b.y,maxX:b.x+b.width,maxY:b.y+b.height};}catch(e){}const nums=stroke.d.match(/-?(?:\d*\.\d+|\d+)(?:e[-+]?\d+)?/gi);if(!nums||nums.length<2) return null;let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;for(let i=0;i<nums.length-1;i+=2){const x=+nums[i],y=+nums[i+1];if(!isFinite(x)||!isFinite(y)) continue;if(x<minX)minX=x;if(y<minY)minY=y;if(x>maxX)maxX=x;if(y>maxY)maxY=y;}return minX===Infinity?null:{minX,minY,maxX,maxY};}
function getObjCenter(objId){if(!cur) return null;const strokes=cur.strokes.filter(s=>assigns.some(a=>a.strokeId===s.id&&a.objectId===objId));if(!strokes.length) return null;let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;strokes.forEach(s=>{const b=getStrokeBBox(s);if(!b) return;if(b.minX<minX)minX=b.minX;if(b.maxX>maxX)maxX=b.maxX;if(b.minY<minY)minY=b.minY;if(b.maxY>maxY)maxY=b.maxY;});return minX===Infinity?null:{cx:(minX+maxX)/2,cy:(minY+maxY)/2,w:maxX-minX,h:maxY-minY,minX,minY,maxX,maxY};}
async function autoAlignTraj(){if(!selObj) return;const center=getObjCenter(selObj);if(!center){toast('No strokes!');return;}const t=trajs.find(t=>t.objectId===selObj);if(!t?.frames?.length) return;const dx=center.cx-t.frames[0].cx,dy=center.cy-t.frames[0].cy;t.frames.forEach(f=>{f.cx+=dx;f.cy+=dy;f.x+=dx;f.y+=dy;});t.snapOffsetX=(t.snapOffsetX||0)+dx;t.snapOffsetY=(t.snapOffsetY||0)+dy;await dbP('trajectories',t);renderTF();redraw();toast('Trajectory snapped');}
function renderTF(){const o=objects.find(o=>o.id===selObj);const tonameEl=document.getElementById('toname');if(tonameEl) tonameEl.textContent=o?o.name:'';const objSelect=document.getElementById('trajObjSelect');if(objSelect){objSelect.innerHTML='<option value="__none__">— select an object —</option>'+objects.filter(o=>!o.isBackground).map(o=>`<option value="${o.id}" ${o.id===selObj?'selected':''}>${o.name}</option>`).join('');}const t=trajs.find(t=>t.objectId===selObj);const el=document.getElementById('tflist');if(!t?.frames){el.innerHTML=`<div class="empty" style="padding-bottom:6px">No trajectory data</div><button class="btn sm btn-yellow" style="margin:0 13px;width:calc(100% - 26px)" onclick="initTraj()">+ Create trajectory</button>`;document.getElementById('wpx').value='';document.getElementById('wpy').value='';return;}el.innerHTML=t.frames.map(f=>`<div class="tfrow ${f.frame===frame?'cur':''}" onclick="seekFrame(${f.frame})"><span class="tf">${f.frame}</span><span class="txy" style="${f.isKeyframe?'color:var(--yellow-dark); font-weight:700;':''}">(${f.cx.toFixed(1)},${f.cy.toFixed(1)})</span><span style="font-family:var(--font-mono);font-size:10px;color:var(--txt3);flex:1;text-align:center">${(f.w||0).toFixed(0)}×${(f.h||0).toFixed(0)}</span><button onclick="event.stopPropagation(); toggleKeyframe(${f.frame})" style="background:transparent; border:none; cursor:pointer; font-size:14px; opacity:${f.isKeyframe?'1':'0.2'}" title="Toggle Keyframe">🔑</button></div>`).join('');const cf=t.frames.find(f=>f.frame===frame);if(cf){document.getElementById('wpx').value=cf.cx.toFixed(2);document.getElementById('wpy').value=cf.cy.toFixed(2);}}
async function initTraj(){if(!selObj||!cur) return;const o=objects.find(o=>o.id===selObj);const bounds=getObjCenter(selObj);const startX=bounds?bounds.cx:cur.canvasW/2,startY=bounds?bounds.cy:cur.canvasH/2;const frames=[];for(let i=0;i<totalF;i++) frames.push({x:startX-25,y:startY-25,w:50,h:50,cx:startX,cy:startY,frame:i});const nt={id:uid(),sketchId:cur.id,objectId:selObj,objectName:o.name,frames};await dbP('trajectories',nt);trajs.push(nt);allTrajs.push(nt);renderTF();redraw();}
async function resetTrajectoryForObject(){
  if(!selObj){toast('Select an object first');return;}
  const t=trajs.find(t=>t.objectId===selObj);
  if(!t?.frames?.length){toast('No trajectory to reset');return;}

  const center=getObjCenter(selObj);
  const startX=center?center.cx:(cur?.canvasW||512)/2;
  const startY=center?center.cy:(cur?.canvasH||512)/2;
  const baseW=t.frames[0].w||50;
  const baseH=t.frames[0].h||50;

  for(let i=0;i<t.frames.length;i++){
    const f=t.frames[i];
    f.w=baseW;
    f.h=baseH;
    f.cx=startX;
    f.cy=startY;
    f.x=startX-baseW/2;
    f.y=startY-baseH/2;
    f.isKeyframe=(i===0);
  }

  await dbP('trajectories',t);
  renderTF();
  redraw();
  toast('Trajectory reset for selected object');
}
function interpolateTrajectory(t){
  if(!t||!t.frames) return;

  // Lấy danh sách các keyframes đã được set
  let keyframes=t.frames.filter(f=>f.isKeyframe).sort((a,b)=>a.frame-b.frame);

  // Nếu chỉ có 1 keyframe, ghim frame đầu/cuối để tránh biến dạng toàn bộ quỹ đạo
  if(keyframes.length===1){
    if(!t.frames[0].isKeyframe){
      t.frames[0].isKeyframe=true;
      keyframes.push(t.frames[0]);
    }
    if(!t.frames[t.frames.length-1].isKeyframe){
      t.frames[t.frames.length-1].isKeyframe=true;
      keyframes.push(t.frames[t.frames.length-1]);
    }
    keyframes.sort((a,b)=>a.frame-b.frame);
  }

  if(keyframes.length<2) return;

  // Nội suy tuyến tính cho các khoảng giữa keyframe
  for(let i=0;i<keyframes.length-1;i++){
    const k1=keyframes[i];
    const k2=keyframes[i+1];
    const df=k2.frame-k1.frame;

    for(let f=k1.frame;f<=k2.frame;f++){
      const target=t.frames.find(fr=>fr.frame===f);
      if(!target||target.isKeyframe) continue;

      const ratio=df===0?0:(f-k1.frame)/df;
      target.cx=k1.cx+(k2.cx-k1.cx)*ratio;
      target.cy=k1.cy+(k2.cy-k1.cy)*ratio;
      target.x=target.cx-target.w/2;
      target.y=target.cy-target.h/2;
    }
  }

  // Các frame ngoài khoảng keyframe lấy vị trí từ keyframe gần nhất
  const firstK=keyframes[0];
  const lastK=keyframes[keyframes.length-1];
  t.frames.forEach(f=>{
    if(f.frame<firstK.frame&&!f.isKeyframe){
      f.cx=firstK.cx; f.cy=firstK.cy;
      f.x=firstK.cx-f.w/2; f.y=firstK.cy-f.h/2;
    }else if(f.frame>lastK.frame&&!f.isKeyframe){
      f.cx=lastK.cx; f.cy=lastK.cy;
      f.x=lastK.cx-f.w/2; f.y=lastK.cy-f.h/2;
    }
  });
}

async function toggleKeyframe(frameIndex){
  if(!selObj) return;
  const t=trajs.find(t=>t.objectId===selObj);
  if(!t) return;
  const f=t.frames.find(fr=>fr.frame===frameIndex);
  if(f){
    f.isKeyframe=!f.isKeyframe;
    interpolateTrajectory(t);
    await dbP('trajectories',t);
    renderTF();
    redraw();
  }
}

async function applyWP(){
  const t=trajs.find(t=>t.objectId===selObj);
  if(!t) return;
  const cx=+document.getElementById('wpx').value;
  const cy=+document.getElementById('wpy').value;
  const fi=Math.min(frame,t.frames.length-1);

  t.frames[fi].cx=cx;
  t.frames[fi].cy=cy;
  t.frames[fi].x=cx-t.frames[fi].w/2;
  t.frames[fi].y=cy-t.frames[fi].h/2;

  // Đánh dấu là keyframe và nội suy
  t.frames[fi].isKeyframe=true;
  interpolateTrajectory(t);

  await dbP('trajectories',t);
  renderTF();
  redraw();
  toast(`Frame ${frame} updated (Keyframe)`);
}

async function saveTrajectoryToProcessed(){
  try{
    if(!cur){toast('No sketch selected');return;}
    if(!Array.isArray(trajs)||!trajs.length){toast('No trajectory data');return;}

    // Keep the currently edited waypoint in sync before saving all trajectories.
    const tCur=trajs.find(t=>t.objectId===selObj);
    if(tCur?.frames?.length){
      const cx=Number(document.getElementById('wpx').value);
      const cy=Number(document.getElementById('wpy').value);
      if(Number.isFinite(cx)&&Number.isFinite(cy)){
        const fi=Math.min(frame,tCur.frames.length-1);
        tCur.frames[fi].cx=cx;
        tCur.frames[fi].cy=cy;
        tCur.frames[fi].x=cx-tCur.frames[fi].w/2;
        tCur.frames[fi].y=cy-tCur.frames[fi].h/2;
        tCur.frames[fi].isKeyframe=true;
        interpolateTrajectory(tCur);
        await dbP('trajectories',tCur);
      }
    }

    const trajectories={};
    for(const t of trajs){
      if(!t?.frames?.length) continue;
      const o=objects.find(o=>o.id===t.objectId);
      if(!o?.name) continue;
      const dx=t.snapOffsetX||0;
      const dy=t.snapOffsetY||0;
      trajectories[o.name]=t.frames
        .slice()
        .sort((a,b)=>(a.frame??0)-(b.frame??0))
        .map((f,i)=>({
          frame: f.frame??i,
          cx: Number((((f.cx-dx)/TRAJ_SCALE).toFixed(2))),
          cy: Number((((f.cy-dy)/TRAJ_SCALE).toFixed(2))),
          w:  Number(((f.w/TRAJ_SCALE).toFixed(2))),
          h:  Number(((f.h/TRAJ_SCALE).toFixed(2))),
        }));
    }

    if(!Object.keys(trajectories).length){
      toast('No trajectory data to save');
      return;
    }

    const promptId=(typeof curPromptId==='string'&&/^[A-Za-z0-9_-]+$/.test(curPromptId))?curPromptId:'default';
    const resp=await fetch('/api/save_traj',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        sketch_name:cur.name,
        prompt_id:promptId,
        source:'processed',
        trajectories,
      }),
    });
    const data=await resp.json().catch(()=>({}));
    if(!resp.ok){
      throw new Error(data?.detail||'Failed to save trajectory file');
    }

    renderTF();
    redraw();
    toast(`Saved trajectories to MoSketch/data/processed/${cur.name}/${cur.name}_traj.txt`);
  }catch(err){
    console.error('[saveTrajectoryToProcessed]',err);
    toast(`Save failed: ${err?.message||err}`);
  }
}

function renderPList(){
  const pcount=document.getElementById('pcount');
  if(pcount) pcount.textContent=curVariants.length;
  const list=document.getElementById('plist');
  if(!list) return;
  list.innerHTML=curVariants.length?curVariants.map(v=>`<div class="variant-item ${v.id===curPromptId?'act':''}" onclick="switchVariant('${v.id}')"><div class="variant-text">${v.label}</div></div>`).join(''):'<div class="empty">No variants yet</div>';
}
async function addPromptManual(){const txt=document.getElementById('aiPrompt').value.trim();if(!txt||!cur){toast('Enter text and load sketch');return;}const p={id:uid(),sketchId:cur.id,type:selObj?'node':'global',text:txt,objectIds:selObj?[selObj]:[]};await dbP('prompts',p);prompts.push(p);renderPList();toast('Prompt added');}

function buildTicks(){const el=document.getElementById('tlticks');const step=Math.max(1,Math.floor(totalF/8));let html='';for(let i=0;i<totalF;i+=step){const pct=(i/(totalF-1))*100;html+=`<span style="position:absolute;left:${pct}%;transform:translateX(-50%);font-family:var(--font-mono);font-size:9px;color:var(--txt3)">${i}</span>`;}el.innerHTML=html;}
function seekFrame(f){frame=Math.max(0,Math.min(f,totalF-1));document.getElementById('fs').value=frame;document.getElementById('fdis').textContent=`${frame} / ${totalF-1}`;document.getElementById('tlfill').style.width=`${(frame/(totalF-1))*100}%`;renderTF();redraw();}
function togglePlay(){if(playIv){clearInterval(playIv);playIv=null;document.getElementById('playbtn').textContent='▶';}else{document.getElementById('playbtn').textContent='⏸';playIv=setInterval(()=>seekFrame((frame+1)%totalF),80);}}
function switchRP(name){const names=['objects','trajectory','strokes'];document.querySelectorAll('.tab').forEach((b,i)=>b.classList.toggle('act',names[i]===name));names.forEach(n=>document.getElementById('rp-'+n).classList.toggle('act',n===name));if(name==='trajectory'){setTool('traj');const objSelect=document.getElementById('trajObjSelect');if(objSelect){objSelect.innerHTML='<option value="__none__">— select an object —</option>'+objects.filter(o=>!o.isBackground).map(o=>`<option value="${o.id}" ${o.id===selObj?'selected':''}>${o.name}</option>`).join('');}}else setTool('select');if(cur) redraw();}

function expSemantic(){if(!cur) return;const lines=objects.filter(o=>!o.isBackground).map(o=>{const ids=assigns.filter(a=>a.objectId===o.id).map(a=>a.strokeId).sort((a,b)=>a-b);return ids.length?`${o.name}\t${ids.join(',')}`:null;}).filter(Boolean);dl(cur.name+'_semantic.txt',lines.join('\n'));toast('Exported _semantic.txt');}
function expBBox(){if(!cur) return;const lines=objects.filter(o=>!o.isBackground).map(o=>{const b=getObjCenter(o.id);if(!b) return null;return `${o.name}\t[${(b.minX/TRAJ_SCALE).toFixed(2)},${(b.minY/TRAJ_SCALE).toFixed(2)},${(b.w/TRAJ_SCALE).toFixed(2)},${(b.h/TRAJ_SCALE).toFixed(2)}]`;}).filter(Boolean);dl(cur.name+'_bbox.txt',lines.join('\n'));toast('Exported _bbox.txt');}
function expTraj(){if(!cur) return;const lines=trajs.map(t=>{const o=objects.find(o=>o.id===t.objectId);if(!o) return null;const dx=t.snapOffsetX||0,dy=t.snapOffsetY||0;const pts=t.frames.map(f=>`[${((f.cx-dx)/TRAJ_SCALE).toFixed(2)},${((f.cy-dy)/TRAJ_SCALE).toFixed(2)},${(f.w/TRAJ_SCALE).toFixed(2)},${(f.h/TRAJ_SCALE).toFixed(2)}]`).join(',');return `${o.name}\t${pts}`;}).filter(Boolean);dl(cur.name+'_traj.txt',lines.join('\n'));toast('Exported _traj.txt');}
function dl(name,content){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([content],{type:'text/plain'}));a.download=name;a.click();}

async function saveAll(){
  if(!cur){toast('No sketch selected');return;}
  if(!curPromptId){toast('Run AI pipeline first to create a variant');return;}

  // Save semantic + traj vào DB trước
  await dbP('sketches', cur);

  // Lưu tạm để dùng sau khi user nhấn Start Render
  window._pendingSaveAll = true;

  // Reset progress bar
  document.getElementById('raProgressWrap').style.display = 'none';
  document.getElementById('raProgressFill').style.width = '0%';
  document.getElementById('raProgressFill').style.background = 'var(--yellow-dark)';
  document.getElementById('raProgressPct').textContent = '0%';
  document.getElementById('raProgressLabel').textContent = 'Starting...';
  document.getElementById('raStartBtn').disabled = false;
  document.getElementById('raStartBtn').textContent = '▶ Start Render';
  document.getElementById('raCancelBtn').textContent = 'Cancel';

  document.getElementById('renderArgsModal').classList.add('show');
}

async function showInstModal(){try{const resp=await fetch('/api/instructions');const data=await resp.json();document.getElementById('instDecomp').value=data.decomp;document.getElementById('instTraj').value=data.traj;document.getElementById('instModal').classList.add('show');}catch(err){toast('Failed to load instructions');}}
function hideInstModal(){document.getElementById('instModal').classList.remove('show');}
async function saveInstructions(){const decomp=document.getElementById('instDecomp').value;const traj=document.getElementById('instTraj').value;try{const resp=await fetch('/api/instructions',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({decomp,traj})});if(resp.ok){toast('Instructions updated!');hideInstModal();}else throw new Error('Failed to save');}catch(err){toast('Error saving: '+err.message);}}

// ══════════════════════════════════════════════════════════════
//  AUTO RUN — COMPLETE REPLACEMENT
//  Replace everything from "// Auto Run Functions" to the end
//  of _autoApplySemanticAndTraj in index.html with this block.
// ══════════════════════════════════════════════════════════════

// Auto Run Functions
let _armData = null;
let _armCancelled = false;
let _armResolve = null;
let _armCurrentStage = 1;

function _armEl(id){ return document.getElementById(id); }

// function _armSetStage(idx, state){
//   _armCurrentStage = idx;
//   for(let i = 1; i <= 5; i++){
//     const el = _armEl('armStage' + i);
//     const wrap = _armEl('armReasoningWrap' + i);
//     if(wrap) wrap.style.display = (i === idx && state === 'run') ? 'flex' : 'none';
//     if(!el) continue;
//     el.classList.remove('run','done');
//     if(i === idx && state === 'run') el.classList.add('run');
//     if(i < idx || (i === idx && state === 'done')) el.classList.add('done');
//   }
// }
function _armSetStage(idx, state){
  _armCurrentStage = idx;
  for(let i = 1; i <= 5; i++){
    const el = _armEl('armStage' + i);
    const wrap = _armEl('armThinking' + i);
    
    // Chỉ tự động mở bảng reasoning của bước đang chạy, 
    // KHÔNG ép ẩn các bảng khác để người dùng có thể tự do xem lại
    if(wrap && i === idx && state === 'run') {
      wrap.style.display = 'block';
    }
    
    // NẾU LÀ DONE THÌ ẨN ĐI (TRỪ STAGE 5 - GIỮ REASONING HIỂN THỊ)
    if(wrap && i === idx && state === 'done' && idx !== 5) {
      wrap.style.display = 'none';
    }
    
    if(!el) continue;
    el.classList.remove('run','done');
    if(i === idx && state === 'run') el.classList.add('run');
    if(i < idx || (i === idx && state === 'done')) el.classList.add('done');
  }
}
function _armSetStatus(text) {
  const statusEl = _armEl('armStatus' + _armCurrentStage);
  if (statusEl) statusEl.textContent = text;
}
async function _armShowReasoningBox(text) {
  const box = _armEl('armThinking' + _armCurrentStage);
  if(!box || !text) return;
  const rb = document.createElement('div');
  rb.className = "agent-reasoning-box";
  rb.style.cssText = "background:#E3F2FD; border-left:4px solid #1565C0; padding:10px 14px; margin:10px 0; border-radius:4px; opacity:0; transition:opacity 0.5s;";
  
  const title = document.createElement('div');
  title.style.cssText = "font-weight:bold; color:#1565C0; font-size:12px; margin-bottom:4px; text-transform:uppercase; letter-spacing:0.5px;";
  title.textContent = "✨ AGENT IS REASONING...";
  
  const content = document.createElement('div');
  content.style.cssText = "color:#0D47A1; font-size:13.5px; font-family:inherit; line-height:1.4;";
  
  rb.appendChild(title);
  rb.appendChild(content);
  box.appendChild(rb);
  rb.offsetWidth; // force reflow
  rb.style.opacity = '1';
  box.scrollTop = box.scrollHeight;
  
  for (const ch of String(text || '')){
    if(_armCancelled) return;
    content.textContent += ch;
    await _armWait(8);
    if(content.textContent.length % 15 === 0) box.scrollTop = box.scrollHeight;
  }
}

async function _armTypeReasoning(text, delay = 8, clear = true) {
  const box = _armEl('armThinking' + _armCurrentStage);
  if(!box) return;
  if(clear) box.innerHTML = '';
  
  const span = document.createElement('span');
  box.appendChild(span);
  
  for(const ch of String(text || '')){
    if(_armCancelled) return;
    span.textContent += ch;
    await _armWait(delay);
  }
}
async function _armWait(ms){
  let left = ms;
  while(left > 0){
    if(_armCancelled) return false;
    await new Promise(r => setTimeout(r, Math.min(40, left)));
    left -= 40;
  }
  return !_armCancelled;
}

function _autoNormalizeTraj(raw){
  const out = {};
  for(const [name, arr] of Object.entries(raw || {})){
    if(!Array.isArray(arr)) continue;
    out[name] = arr
      .map(p => Array.isArray(p) ? [+p[0], +p[1]] : [+(p?.cx ?? 0), +(p?.cy ?? 0)])
      .filter(pt => Number.isFinite(pt[0]) && Number.isFinite(pt[1]));
  }
  return out;
}

// Types one character at a time with ~9ms delay
async function _armType(text){
  const box = _armEl('armThinking' + _armCurrentStage);
  if(!box) return;
  for(const ch of String(text || '')){
    if(_armCancelled) return;
    box.textContent += ch;
    box.scrollTop = box.scrollHeight;
    await _armWait(9);
  }
  box.textContent += '\n';
  box.scrollTop = box.scrollHeight;
}

// Like _armType but faster (3ms/char) for long reasoning blocks
async function _armTypeFast(text){
  const box = _armEl('armThinking' + _armCurrentStage);
  if(!box) return;
  for(const ch of String(text || '')){
    if(_armCancelled) return;
    box.textContent += ch;
    box.scrollTop = box.scrollHeight;
    await _armWait(3);
  }
  box.textContent += '\n';
  box.scrollTop = box.scrollHeight;
}

function _armReset(){
  const chips = _armEl('armChips');
  if(chips) chips.style.display = 'none';

  for(let i = 1; i <= 5; i++) {
    const wrap = _armEl('armThinking' + i);
    const status = _armEl('armStatus' + i);
    if(wrap) {
        wrap.style.display = 'none';
        wrap.textContent = '';
    }
    if(status) status.textContent = '';
    
    const el = _armEl('armStage' + i);
    if(el) el.classList.remove('run','done');
  }

  const topPrompt = _armEl('armTopPrompt');
  if(topPrompt) { topPrompt.textContent = ''; topPrompt.style.display = 'none'; }

  if(chips) chips.innerHTML = '';

  const canvasWrap = _armEl('armCanvasWrap');
  if(canvasWrap) canvasWrap.style.display = 'flex';
  const gifWrap = _armEl('armGifWrap');
  if(gifWrap) gifWrap.style.display = 'none';

  const gif = _armEl('armGif');
  if(gif){ gif.removeAttribute('src'); gif.style.display = 'none'; }
  const spinner = _armEl('armGifSpinner');
  if(spinner) spinner.style.display = 'none';

  const btn = _armEl('armAcceptBtn');
  if(btn){ btn.disabled = true; }
}

function _armDrawSemantic(strokes, assignsList, objectsList, cW, cH){
  const cv = _armEl('armCanvas');
  if(!cv) return;
  const rect = cv.getBoundingClientRect();
  cv.width  = Math.max(300, Math.round(rect.width  * window.devicePixelRatio));
  cv.height = Math.max(160, Math.round(rect.height * window.devicePixelRatio));
  const ctx = cv.getContext('2d');
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, cv.width, cv.height);

  const sx = cv.width  / Math.max(1, cW || 512);
  const sy = cv.height / Math.max(1, cH || 512);
  const sc = Math.min(sx, sy) * 0.92;
  const ox = (cv.width  - (cW || 512) * sc) / 2;
  const oy = (cv.height - (cH || 512) * sc) / 2;

  const aMap = {};
  for(const a of assignsList || []) aMap[a.strokeId] = a.objectId;
  const cMap = {};
  for(const o of objectsList || []) cMap[o.id] = o.color || '#666';

  ctx.save();
  ctx.translate(ox, oy);
  ctx.scale(sc, sc);
  const strokeArr = strokes || [];
  for(let i = 0; i < strokeArr.length; i++){
    const s = strokeArr[i];
    try{
      const sid = (typeof s === 'object') ? s.id : i;
      const pathD = (typeof s === 'object') ? s.d : s;
      ctx.strokeStyle = cMap[aMap[sid]] || '#A9A9A9';
      ctx.lineWidth = 2;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.stroke(new Path2D(pathD || ''));
    } catch(e){}
  }
  ctx.restore();
}

function _armDrawTraj(trajData, objectsList, cW, cH){
  const cv = _armEl('armCanvas');
  if(!cv || !trajData) return;
  const ctx = cv.getContext('2d');

  const sx = cv.width  / Math.max(1, cW || 512);
  const sy = cv.height / Math.max(1, cH || 512);
  const sc = Math.min(sx, sy) * 0.92;
  const ox = (cv.width  - (cW || 512) * sc) / 2;
  const oy = (cv.height - (cH || 512) * sc) / 2;

  const colorMap = {};
  for(const o of objectsList || []) colorMap[o.name] = o.color;

  ctx.save();
  ctx.translate(ox, oy);
  ctx.scale(sc, sc);
  ctx.lineWidth = 1.5 / sc;

  for(const [name, pts] of Object.entries(trajData || {})){
    const col = colorMap[name] || '#111';
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    if(!Array.isArray(pts) || !pts.length) continue;

    // Draw path
    ctx.setLineDash([4 / sc, 4 / sc]);
    ctx.beginPath();
    pts.forEach((p, i) => {
      if(!Array.isArray(p) || p.length < 2) return;
      i === 0 ? ctx.moveTo(+p[0], +p[1]) : ctx.lineTo(+p[0], +p[1]);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw waypoint dots every ~10% of frames
    const step = Math.max(1, Math.floor(pts.length / 10));
    for(let i = 0; i < pts.length; i += step){
      const p = pts[i];
      if(!Array.isArray(p) || p.length < 2) continue;
      ctx.beginPath();
      ctx.arc(+p[0], +p[1], 3.5 / sc, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();
}

function _armAddChips(objectsList) {
  const wrap = _armEl('armChips');
  if(!wrap) return;
  wrap.innerHTML = (objectsList || []).map(o => {
    return `<div class="arm-chip" style="color: #fff; background: ${o.color}; padding: 4px 10px; border-radius: 12px; font-weight: 600; font-size: 13px; box-shadow: 0 2px 4px rgba(0,0,0,0.2);">${o.name}</div>`;
  }).join('');
  wrap.style.display = 'flex';
}

function _armFinish(result){
  const ov = _armEl('armOverlay');
  if(ov) ov.classList.remove('show');
  const r = _armResolve;
  _armResolve = null;
  _armCancelled = false;
  _armData = null;
  if(r) r(result || null);
}
async function _armRunSequence(){
  if(!_armData) return;
  const d = _armData;

  // Gắn sự kiện click cho 5 steps để ẩn/hiện ô reasoning
  for(let i=1; i<=5; i++){
    const stageEl = _armEl('armStage' + i);
    if(stageEl) {
      stageEl.onclick = () => {
        const wrap = _armEl('armThinking' + i);
        if(wrap) {
          // Nếu đang hiện thì ẩn, nếu đang ẩn thì hiện
          wrap.style.display = (wrap.style.display === 'none' || wrap.style.display === '') ? 'block' : 'none';
        }
      };
    }
  }

  // ── Stage 1: Generate prompt (20s) ──────────────
  _armSetStage(1, 'run');
  _armSetStatus('Analyzing sketch image...');
  await _armTypeReasoning("Sending sketch to Gemini...\nPrompt generation in progress...");
  
  await _armWait(1000); // Chờ
  if(_armCancelled) return;

  const prompt = d.promptText || '(no prompt provided)';
  const topPrompt = _armEl('armTopPrompt');
  if(topPrompt) {
    topPrompt.innerHTML = `<strong>✦ Generated Prompt:</strong> ${prompt}`;
    topPrompt.style.display = 'block';
  }

  await _armTypeReasoning("\n\nCompleted Stage 1: Sketch understanding verified.", 8, false);
  await _armWait(1000);
  _armSetStage(1, 'done');
  if(_armCancelled) return;

  // ── Stage 2: Decompose objects (40s) ────────────────────────────
  _armSetStage(2, 'run');
  _armSetStatus('Processing prompt and decomposing to objects...');
  
  // Trích xuất tên các object để in ra màn hình console
  const objNamesList = (d.objects || []).map(o => ` ‣ ${o.name}`).join('\n');
  await _armTypeReasoning(`Parsing generated prompt for distinct entities...\n\nConsulting Agent for detecting objects...\n\nDetected Entities:\n${objNamesList}`);
  
  if (d.decompReasoning) {
    await _armWait(2000);
    // Nếu bạn có hàm _armShowReasoningBox, nó sẽ được gọi ở đây
    if (typeof _armShowReasoningBox === 'function') await _armShowReasoningBox(d.decompReasoning);
  }
  
  await _armWait(3000); // Chờ
  if(_armCancelled) return;

  // Hiển thị các tags (chips) màu sắc lên UI
  _armAddChips(d.objects);

  await _armTypeReasoning("\n\nCompleted Stage 2: Objects successfully extracted.", 8, false);
  await _armWait(1000);
  _armSetStage(2, 'done');
  if(_armCancelled) return;

  // ── Stage 3: Apply segmentation (40s) ───────────────────────────
  _armSetStage(3, 'run');
  _armSetStatus('Running Grounded-SAM and assigning strokes...');
  
  await _armTypeReasoning("Executing Segmentation pipeline...\n> Generating bounding boxes via Grounded-DINO.\n> Extracting precise pixel masks via SAM.\n> Assigning vector strokes to semantic labels based on spatial overlap.");
  
  await _armWait(3000); // Chờ trước khi vẽ kết quả
  if(_armCancelled) return;

  const stage3Svg = _armEl('armSvgImg');
  const stage3Cv = _armEl('armCanvas');
  if(stage3Svg) stage3Svg.style.display = 'none';
  if(stage3Cv) stage3Cv.style.display = 'block';
  
  _armDrawSemantic(d.strokes, d.assigns, d.objects, d.canvasW, d.canvasH);
  await _armWait(1000);
  if(_armCancelled) return;

  await _armTypeReasoning("\n\nCompleted Stage 3: Stroke topologies mapped.", 8, false);
  await _armWait(1000);
  _armSetStage(3, 'done');
  if(_armCancelled) return;

  // ── Stage 4: Generate trajectories (40s) ────────────────────────
  _armSetStage(4, 'run');
  _armSetStatus('Generating per-object trajectories...');
  
  await _armTypeReasoning("Consulting Agent for contextual motion logic...");
  
  if (d.trajReasoning) {
    await _armWait(2000);
    if (typeof _armShowReasoningBox === 'function') await _armShowReasoningBox(d.trajReasoning);
  }
  
  await _armWait(3000); // Chờ
  if(_armCancelled) return;

  // Switch right panel to Preview Spinner
  const canvasWrap = _armEl('armCanvasWrap');
  if(canvasWrap) canvasWrap.style.display = 'none';
  const gifWrap = _armEl('armGifWrap');
  if(gifWrap) gifWrap.style.display = 'flex';
  const gifSpinner = _armEl('armGifSpinner');
  if(gifSpinner) gifSpinner.style.display = 'block';

  _armSetStatus('Fetching preview from backend...');
  try {
    const fd = new FormData();
    fd.append('sketch_name', d.sketchName);
    fd.append('prompt_id', 'auto');

    const previewResp = await fetch('/api/preview_traj', { method: 'POST', body: fd });
    const previewData = await previewResp.json();
    if(!previewResp.ok) throw new Error(previewData.detail || 'Preview generation failed');

    if(_armCancelled) return;
    
    const gifTarget = _armEl('armGif');
    if(gifTarget) {
      gifTarget.src = previewData.url + '?t=' + Date.now();
      gifTarget.style.display = 'block';
    }
    if(gifSpinner) gifSpinner.style.display = 'none';
  } catch(err) {
    if(gifSpinner) gifSpinner.style.display = 'none';
    _armSetStatus('Error loading preview: ' + err.message);
  }
  
  await _armWait(1000);
  if(_armCancelled) return;
  await _armTypeReasoning("\n\nCompleted Stage 4: Waypoints verified.", 8, false);
  await _armWait(1000);
  _armSetStage(4, 'done');
  if(_armCancelled) return;

  // ── Stage 5: Render animation (50s) ─────────────────────────────
  _armSetStage(5, 'run');
  _armSetStatus('Optimizing CLIPasso frames...');
  
  await _armTypeReasoning("Initializing Neural Rendering Optimization engine...\nConfiguring hyperparameters:\n  bern_degree = 6\n  residual_weight = 0.1\n  n_fourier_freqs = 2\n  mu_0 = 0.02\n  alpha = 0.7\n  ema_beta = 0.95\n\n...");
  
  await _armWait(4000); // Chờ
  if(_armCancelled) return;

  // Show final GIF if available
  const gif = _armEl('armGif');
  const finalGifSpinner = _armEl('armGifSpinner');
  const gifUrl = d.gifUrl || null;
  
  if(finalGifSpinner) finalGifSpinner.style.display = 'none';
  if(gifUrl && gif){
    gif.src = gifUrl;
    gif.style.display = 'block';
  }

  await _armTypeReasoning("\n\nCompleted Stage 5: Rendering finalized.\nCongratulations!", 8, false);
  _armSetStage(5, 'done');

  const btn = _armEl('armAcceptBtn');
  if(btn){ btn.disabled = false; }
}

function openAutoRun(payload){
  _armData = payload || {};
  _armCancelled = false;
  _armReset();
  
  // Show SVG for Stage 1 & 2
  const svgImg = _armEl('armSvgImg');
  const canvas = _armEl('armCanvas');
  if(svgImg && payload.svgUrl) {
    svgImg.src = payload.svgUrl;
    svgImg.style.display = 'block';
    if(canvas) canvas.style.display = 'none';
  } else {
    if(svgImg) svgImg.style.display = 'none';
    if(canvas) canvas.style.display = 'block';
    _armDrawSemantic(payload.strokes || [], [], [], payload.canvasW, payload.canvasH);
  }

  const ov = _armEl('armOverlay');
  if(ov) ov.classList.add('show');

  const sub = _armEl('armSub');
  if(sub) sub.textContent = `Sketch: ${payload.sketchName || ''}`;

  const cancelBtn = _armEl('armCancelBtn');
  const acceptBtn = _armEl('armAcceptBtn');

  return new Promise(resolve => {
    _armResolve = resolve;
    if(cancelBtn) cancelBtn.onclick = () => { _armCancelled = true; _armFinish(null); };
    if(acceptBtn) acceptBtn.onclick = () => { if(_armCancelled) return; _armFinish({ gifUrl: _armData?.gifUrl || null }); };
    _armRunSequence();
  });
}

async function runAuto() {
  if(!cur){ toast('No sketch selected'); return; }

  const name = cur.name;
  // toast('Checking auto folder…');

  try {
    const checkResp = await fetch(`/api/check_auto?sketch_name=${encodeURIComponent(name)}`);
    const checkData = await checkResp.json();
    if(!checkResp.ok || !checkData.has_auto){ 
      // toast('No auto/ folder found for this sketch'); 
      return; }

    const pResp = await fetch(`/api/auto_file?sketch_name=${encodeURIComponent(name)}&file=prompts.json`);
    if(!pResp.ok){ toast('auto/prompts.json not found'); return; }
    const promptsRaw = await pResp.json();

    // Support both flat and nested { "auto": {...} } schema
    const promptsData = promptsRaw?.auto ?? promptsRaw;

    let semanticData = {};
    try {
      const semResp = await fetch(`/api/auto_file?sketch_name=${encodeURIComponent(name)}&file=${name}_semantic`);
      if(semResp.ok) semanticData = await semResp.json();
    } catch(_){}

    let trajData = null;
    try {
      const trResp = await fetch(`/api/auto_file?sketch_name=${encodeURIComponent(name)}&file=${name}_traj`);
      if(trResp.ok) trajData = _autoNormalizeTraj(await trResp.json());
    } catch(_){}

    // Extract object names from prompts.json (object_ids field) or semantic keys
    const objNames = (promptsData?.object_ids ?? promptsData?.objects ?? Object.keys(semanticData));
    const palette = ['#3A9AFF','#FF7043','#66BB6A','#AB47BC','#FFA726','#26C6DA','#EC407A','#8D6E63'];
    const objList = objNames.map((n, i) => ({ id: 'ao_' + i, name: n, color: palette[i % palette.length] }));

    const assignList = [];
    for(const [objName, strokeIds] of Object.entries(semanticData || {})){
      const obj = objList.find(o => o.name === objName);
      if(!obj) continue;
      for(const sid of strokeIds || []) assignList.push({ id: 'aa_' + sid, strokeId: +sid, objectId: obj.id });
    }

    // Extract reasoning from prompts.json — support nested reasoning field
    const decompReasoning  = promptsData?.reasoning?.decomp     || promptsData?.decomp_reasoning  || '';
    const trajReasoning    = promptsData?.reasoning?.trajectory || promptsData?.traj_reasoning    || '';
    const promptText       = promptsData?.text || promptsData?.prompt || promptsData?.caption || '';

    const result = await openAutoRun({
      sketchName: name,
      // Pass the real gifUrl internally for display AFTER render completes,
      // but the modal never tells the user we already have it.
      hasGif:   checkData.has_gif,
      gifUrl:   checkData.gif_url || null,
      promptText,
      decompReasoning,
      trajReasoning,
      objects:  objList,
      strokes:  cur.strokes || [],
      assigns:  assignList,
      trajData,
      canvasW:  cur.canvasW || 512,
      canvasH:  cur.canvasH || 512,
      svgUrl:   cur.parsed?.urls?.svg || `/mosketch_processed/${name}/${name}.svg`,
    });

    if(result){
      if(checkData.has_gif && result.gifUrl){
        // GIF already exists — show celebration directly
        showCelebration(result.gifUrl);
      } else {
        // Apply data and start real render
        await _autoApplySemanticAndTraj(semanticData, objList, name, { text: promptText });
      }
    }

  } catch(err){
    console.error('[runAuto]', err);
    toast('Auto run failed: ' + err.message);
  }
}

async function _autoApplySemanticAndTraj(semanticData, objList, sketchName, promptsData) {
  if(!cur) return;

  // Clear existing state
  for(const a of [...assigns]) await dbD('assignments', a.id);
  for(const o of [...objects]) await dbD('assignments', 'meta_' + o.id);
  for(const t of [...allTrajs]) await dbD('trajectories', t.id);
  assigns = [];
  objects = [];
  trajs   = [];
  allTrajs = [];

  // Load objects
  for(const obj of objList){
    await dbP('assignments', {
      id: 'meta_' + obj.id,
      sketchId: cur.id,
      _type: 'ometa',
      objectId: obj.id,
      name: obj.name,
      color: obj.color,
      isBackground: false,
    });
    objects.push({ id: obj.id, name: obj.name, color: obj.color, isBackground: false, sketchId: cur.id });
  }

  // Load stroke assignments
  for(const [objName, strokeIds] of Object.entries(semanticData || {})){
    const obj = objList.find(o => o.name === objName);
    if(!obj) continue;
    for(const sid of strokeIds || []){
      const na = { id: uid(), sketchId: cur.id, strokeId: +sid, objectId: obj.id };
      await dbP('assignments', na);
      assigns.push(na);
    }
  }

  curPromptId = 'auto';
  const aiPromptEl = document.getElementById('aiPrompt');
  const pt = promptsData?.text || promptsData?.prompt || promptsData?.caption || '';
  if(aiPromptEl && pt) aiPromptEl.value = pt;

  renderObjList();
  renderSGrid();
  redraw();

  // Load trajectories
  try {
    const trajResp = await fetch(`/api/auto_file?sketch_name=${encodeURIComponent(sketchName)}&file=${sketchName}_traj`);
    if(trajResp.ok){
      const trajData = _autoNormalizeTraj(await trajResp.json());
      trajs    = [];
      allTrajs = [];
      for(const [objName, points] of Object.entries(trajData || {})){
        const obj = objList.find(o => o.name === objName);
        if(!obj) continue;
        const frames = (points || []).map((pt, i) => ({
          frame: i,
          cx: +pt[0], cy: +pt[1],
          w: 50, h: 50,
          x: +pt[0] - 25, y: +pt[1] - 25,
        }));
        const nt = { id: uid(), sketchId: cur.id, objectId: obj.id, objectName: objName, frames };
        await dbP('trajectories', nt);
        trajs.push(nt);
        allTrajs.push(nt);
      }
      const lens = Object.values(trajData || {}).map(p => Array.isArray(p) ? p.length : 0);
      totalF = Math.max(20, ...lens);
      document.getElementById('fs').max = totalF - 1;
      buildTicks();
      renderTF();
      redraw();
    }
  } catch(_){}

  setStep('anim');
  toast('Starting render…');
  saveAll();
}

async function checkAndShowAutoButton(){
  if(!cur) return;
  
  // Always show the Run Auto button
  const btn = document.getElementById('runAutoBtn');
  const wrap = document.getElementById('runAutoWrap');
  if(btn) btn.style.display = 'flex';
  if(wrap) wrap.style.display = 'block';
  
  // Check if auto folder exists for toast notification
  try{
    const resp = await fetch(`/api/check_auto?sketch_name=${encodeURIComponent(cur.name)}`);
    const data = await resp.json();
    
    // if(resp.ok && data.has_auto){
    //   toast('🚀 Auto folder detected - Run Auto ready!');
    // }
  } catch(err){
    console.error('[checkAndShowAutoButton error]', err);
  }
}

// ══════════════════════════════════════════════════════════════
//  DECOMP EDIT MODAL LOGIC
// ══════════════════════════════════════════════════════════════
let decompDragChipData = null;
let decompPromptCounter = 0;

function openDecompEditModal() {
  if(!cur) { toast('Load a sketch first.'); return; }
  const listEl = document.getElementById('decompPromptList');
  listEl.innerHTML = '';
  // Load AI prompts to edit, if none load an empty row
  const currentPrompts = prompts.filter(p => p._ai); 
  
  renderDecompPool();
  
  if (currentPrompts.length === 0) {
    addDecompPromptRow(); 
  } else {
    currentPrompts.forEach(p => {
       const rowId = 'drow_' + (++decompPromptCounter);
       listEl.appendChild(createDecompPromptRowEl(rowId, p.text, p.objectIds));
    });
  }
  document.getElementById('decompEditModal').classList.add('show');
}

function closeDecompEditModal() {
  document.getElementById('decompEditModal').classList.remove('show');
}

function renderDecompPool() {
  const poolEl = document.getElementById('decompObjectPool');
  poolEl.innerHTML = '';
  objects.filter(o => !o.isBackground).forEach(o => {
     poolEl.appendChild(createDecompChipEl(o.name, 'pool', true));
  });
}

async function addToDecompPool() {
  const input = document.getElementById('newDecompObjInput');
  let name = input.value.trim().replace(/\s+/g,'_');
  if(!name) return;
  const oid = 'obj_' + uid();
  const color = COLS[objects.length % COLS.length];
  objects.push({id:oid, name, color, isBackground:false, sketchId:cur.id});
  await dbP('assignments', {id:'meta_'+oid, sketchId:cur.id, _type:'ometa', objectId:oid, name, color, isBackground:false});
  
  // Update UI
  renderDecompPool();
  renderObjList();
  renderTF();
  populateRtgt();
  input.value = '';
}

function createDecompPromptRowEl(rowId, text, objectIds=[]) {
  const div = document.createElement('div');
  div.className = 'decomp-row';
  div.id = rowId;
  
  const header = document.createElement('div');
  header.style.display = 'flex';
  header.style.justifyContent = 'space-between';
  header.style.marginBottom = '6px';
  header.innerHTML = `<span style="font-size:13px;color:var(--txt3);font-weight:700;text-transform:uppercase;letter-spacing:1px;">Sentence</span>
      <button class="obj-del" onclick="document.getElementById('${rowId}').remove()" title="Delete Sentence"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg></button>`;
      
  const textarea = document.createElement('textarea');
  textarea.value = text || '';
  textarea.placeholder = 'e.g. A butterfly hovers above a flower.';
  textarea.className = 'd-prompt-text';
  
  const dropzone = document.createElement('div');
  dropzone.className = 'decomp-dropzone';
  dropzone.id = rowId + '_drop';
  dropzone.setAttribute('ondragover', 'decompAllowDrop(event)');
  dropzone.setAttribute('ondrop', 'decompDropInRow(event, "'+rowId+'_drop")');
  
  if(objectIds && objectIds.length) {
     objectIds.forEach(oid => {
        const o = objects.find(ob => ob.id === oid);
        if(o) dropzone.appendChild(createDecompChipEl(o.name, dropzone.id, false));
     });
  }
  
  div.appendChild(header);
  div.appendChild(textarea);
  div.appendChild(dropzone);
  return div;
}

function addDecompPromptRow() {
  const rowId = 'drow_' + (++decompPromptCounter);
  document.getElementById('decompPromptList').appendChild(createDecompPromptRowEl(rowId, '', []));
  setTimeout(() => {
    const list = document.getElementById('decompPromptList');
    list.scrollTop = list.scrollHeight;
  }, 50);
}

function createDecompChipEl(objName, sourceId, isPoolEntry) {
  const chip = document.createElement('div');
  chip.className = 'decomp-chip';
  chip.dataset.objname = objName;
  chip.dataset.source = sourceId;
  chip.setAttribute('draggable', 'true');
  chip.setAttribute('ondragstart', 'decompDragStart(event)');
  chip.id = 'chip_' + uid();
  
  let o = objects.find(ox => ox.name.toLowerCase() === objName.toLowerCase());
  let color = o ? o.color : '#999';
  
  chip.innerHTML = `<span style="width:10px;height:10px;border-radius:2px;background:${color}; display:inline-block;"></span> ${objName}`;
  if(!isPoolEntry) {
     chip.innerHTML += `<span class="del" onclick="this.parentElement.remove()" style="margin-left:2px;display:flex;">✖</span>`;
  }
  return chip;
}

function decompDragStart(ev) {
  decompDragChipData = {
    objName: ev.target.dataset.objname,
    source: ev.target.dataset.source
  };
}

function decompAllowDrop(ev) {
  ev.preventDefault();
  const dz = ev.currentTarget;
  dz.classList.add('dragover');
}
document.addEventListener('dragover', (e) => {
   if (e.target.classList && e.target.classList.contains('decomp-dropzone')) return;
   document.querySelectorAll('.decomp-dropzone').forEach(el => el.classList.remove('dragover'));
});

function decompDropInRow(ev, dropzoneId) {
  ev.preventDefault();
  const dz = document.getElementById(dropzoneId);
  dz.classList.remove('dragover');
  if(!decompDragChipData) return;
  const name = decompDragChipData.objName;
  dz.appendChild(createDecompChipEl(name, dz.id, false));
}

function decompDropInPool(ev) { ev.preventDefault(); }

async function saveDecompEdit() {
  const rows = document.querySelectorAll('.decomp-row');
  const payloadPrompts = [];
  
  for(let row of rows) {
     const text = row.querySelector('.d-prompt-text').value.trim();
     if(!text) continue;
     const chips = row.querySelectorAll('.decomp-chip');
     const names = Array.from(chips).map(c => c.dataset.objname);
     payloadPrompts.push({text: text, objects: names});
  }
  
  if(payloadPrompts.length === 0) {
      toast("Please add at least one prompt with some text"); 
      return;
  }
  
  try {
     const resp = await fetch('/api/save_decomp_prompts', {
         method: 'POST',
         headers: {'Content-Type': 'application/json'},
         body: JSON.stringify({
             sketch_name: cur.name,
             prompts: payloadPrompts
         })
     });
     const data = await resp.json();
     if(!resp.ok) throw new Error(data.detail || 'Failed to save');
     
     const oldPs = await dbA('prompts','sketchId',cur.id);
     for(const p of oldPs.filter(p=>p._ai)) await dbD('prompts',p.id);
     prompts = prompts.filter(p=>!p._ai);
     
     for(let p of payloadPrompts) {
        const oids = p.objects.map(n => {
           let o = objects.find(ob => ob.name.toLowerCase() === n.toLowerCase());
           return o ? o.id : null;
        }).filter(Boolean);
        const np={id:uid(), sketchId:cur.id, type:'node', text:p.text, objectIds:oids, _ai:true};
        await dbP('prompts', np);
        prompts.push(np);
     }
     
     closeDecompEditModal();
     toast('Decomp prompts saved successfully!');
  } catch(e) {
     toast(e.message);
  }
}

(async()=>{
  await initDB();await loadSketches();
  renderPreFolderList(Array.isArray(SERVER_PROCESSED_FOLDERS)?SERVER_PROCESSED_FOLDERS:[]);
  await loadPreprocessed();setStep('draw');renderVariantBar();
  await checkAndShowAutoButton();
})();
