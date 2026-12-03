/* Match the single-qubit viewer: choose device, round and measurement, then see its plot. */
(()=>{
const $=id=>document.getElementById(id),query=new URLSearchParams(location.search);
let data={runs:[],workflows:[],couplers:[]},batch={rows:[]},coupler=query.get('coupler'),round=query.get('workflow'),choice=null,busy=false,detailKey='',version=0;
if(coupler==='all')coupler=null;
const status=s=>({running:'采集中',prepared:'排队',failed:'失败',needs_review:'待复核',blocked:'已阻塞',completed:'采集完成',calibration_succeeded:'粗校准成功',acquiring:'采集中',pending_model_decision:'等待模型决策'}[s]||s||'未记录');
const names={'pair.iqraw':'联合 IQ','pair.coherence':'Ramsey／相干检查','pair.phase_verify':'相位轴检查','pair.cz_diabatic_map':'CZ 参数扫描','pair.cz_phase':'条件相位','pair.cz_local_phase':'局部相位补偿','pair.cz_validate':'独立复核','pair.cz_irb':'门保真度 IRB'};
const id=s=>String(s||'').replace(/_/g,'-'),pct=n=>typeof n==='number'&&Number.isFinite(n)?(100*n).toFixed(2)+'%':'—';
function options(el,rows,value){el.replaceChildren();for(const [v,label]of rows){const o=document.createElement('option');o.value=v;o.textContent=label;el.append(o);}el.value=value||'';}
async function get(url){const c=new AbortController(),timer=setTimeout(()=>c.abort(),18000);try{const r=await fetch(url,{cache:'no-store',signal:c.signal});if(!r.ok)throw Error('HTTP '+r.status);return await r.json();}finally{clearTimeout(timer);}}
function rounds(){const current=(batch.rows||[]).filter(r=>r.coupler===coupler).slice().reverse(),seen=new Set(current.map(r=>r.workflow_id));return [...current,...data.workflows.filter(w=>w.coupler===coupler&&!seen.has(w.workflow_id)&&!w.source_path?.includes('-sq-cz-')).map(w=>({...w,round:w.source_path?.split('/').at(-2),status:w.progress?.status}))];}
function measurements(r){const saved=new Set([...(r?.sessions||[]),...(data.workflows.find(w=>w.workflow_id===r?.workflow_id)?.runs||[])]);return data.runs.filter(x=>saved.has(x.session)).sort((a,b)=>String(a.updated_at||a.session).localeCompare(String(b.updated_at||b.session)));}
function show(reset=false){
 const cs=[...new Set([...(batch.rows||[]).map(r=>r.coupler),...data.couplers.map(r=>r.coupler)])];
 if(!cs.includes(coupler))coupler=batch.active_coupler||cs[0];options($('coupler'),cs.map(c=>[c,id(c)]),coupler);
 const rs=rounds();if(!rs.some(r=>r.workflow_id===round))round=rs[0]?.workflow_id;
 options($('round'),rs.map(r=>[r.workflow_id,`${r.round||r.workflow_id} · ${status(r.status)}`]),round);
 const r=rs.find(r=>r.workflow_id===round),runs=measurements(r);
 if(reset||!runs.some(x=>x.session===choice))choice=runs.at(-1)?.session;
 const counts={};options($('experiment'),runs.map((x,i)=>{counts[x.experiment]=(counts[x.experiment]||0)+1;return [x.session,`${i+1} · ${names[x.experiment]||x.experiment} · 第${counts[x.experiment]}次 · ${status(x.status)}`];}),choice);
 const run=runs.find(x=>x.session===choice);$('selected').textContent=id(coupler)+(run?' · '+(names[run.experiment]||run.experiment):'');
 $('advanced').href='/gates?'+new URLSearchParams({view:'advanced',coupler:coupler||'all',...(round?{workflow:round}:{})});
 $('detail').textContent=`本轮：${status(r?.status)}${r?.reason?'\n原因：'+r.reason:''}`+(run?`\n采集点：${run.completed_points??0} / ${run.expected_points??'—'}\n最近保存：${run.updated_at?new Date(run.updated_at).toLocaleString('zh-CN',{hour12:false}):'未记录'}`:'\n本轮暂无可展示的实验；前置失败不代表完成 CZ 校准。');
 if(!run){version++;detailKey='';$('plot').hidden=true;$('metrics').textContent='尚未测量门保真度';$('analysis').textContent='';return;}
 const siblings=runs.filter(x=>x.experiment===run.experiment);$('repeat-note').textContent=`此实验在本轮共 ${siblings.length} 次。同名不等于参数相同；物理脉冲改变后需要重新测相位、补偿和独立复核。每次具体参数与判断见下方及高级详情。`;
 loadDetail(run);
}
async function loadDetail(run){
 const key=run.session+'|'+run.updated_at;if(key===detailKey)return;detailKey=key;const v=++version;
 $('plot').hidden=true;$('metrics').textContent='读取实测分析…';
 try{
 const d=await get('/cz-detail?session='+encodeURIComponent(run.session));if(v!==version)return;
 const a=d.analysis||{},fit=a.irb||{};
 $('metrics').textContent=a.gate_fidelity_measured&&fit.estimate_available?`CZ 门保真度估计 ${pct(fit.fidelity_estimate)} · 95% 区间 ${(fit.statistical_ci95||[]).map(pct).join(' ～ ')} · 严格验收未自动通过`:'尚未测量门保真度／当前没有可报告的 IRB 估计';
 if(a.recommendation)$('detail').textContent+='\n判断：'+a.recommendation;
 $('analysis').textContent=JSON.stringify({parameters:d.saved_parameters,analysis:a},null,2);
 const pulse=d.saved_parameters?.pulse;
 if(pulse){const note=`本次参数：幅度 ${pulse.amplitude??'—'} · 时长 ${pulse.duration_ns??'—'} ns · Gate-Z ${JSON.stringify(pulse.qubit_z||{})} · 补偿 ${JSON.stringify(pulse.local_phase_rad||{})}`;$('repeat-note').textContent+='\n'+note;}
 if(d.has_plot){const url='/gate-plot?session='+encodeURIComponent(run.session)+'&v='+encodeURIComponent(d.updated_at||'');$('plot-link').href=url;$('plot').src=url;$('plot').hidden=false;}
 else $('detail').textContent+='\n本步骤尚无保存的结果图。';
 }catch(e){if(v!==version)return;detailKey='';$('metrics').textContent='分析读取失败：'+e.message;}
}
function drawBatch(){const c=batch.counts||{};$('summary').textContent=`${batch.status==='completed'?'本批已结束':status(batch.status)} · 目标 ${batch.target_count??0} 轮 · 完整流程 ${batch.full_flow_completed||0} · 粗校准成功 ${batch.successful_count||0} · 待复核 ${c.needs_review||0} · 失败 ${c.failed||0}${batch.cleaned_failed_count?' · 已清理失败记录 '+batch.cleaned_failed_count:''} · ${new Date().toLocaleTimeString('zh-CN')}`;$('rows').replaceChildren();for(const [i,r]of(batch.rows||[]).entries()){const tr=document.createElement('tr');for(const text of[id(r.coupler),i+1,status(r.status),r.stage||'待测',`${r.completed_points??0}/${r.expected_points??'—'}`]){const td=document.createElement('td');td.textContent=text;tr.append(td);}const td=document.createElement('td'),b=document.createElement('button');b.textContent='查看';b.onclick=()=>{coupler=r.coupler;round=r.workflow_id;choice=null;show(true);};td.append(b);tr.append(td);$('rows').append(tr);}}
async function update(){if(busy)return;busy=true;try{const [b,d]=await Promise.all([get('/cz-collection-status'),get('/cz-status?summary=1')]);batch=b;data=d;drawBatch();show();$('error').textContent='';}catch(e){$('error').textContent='刷新失败：'+e.message+'。保留上次数据，稍后重试。';}finally{busy=false;}}
$('coupler').onchange=()=>{coupler=$('coupler').value;round=null;show(true);};$('round').onchange=()=>{round=$('round').value;show(true);};$('experiment').onchange=()=>{choice=$('experiment').value;show();};
$('latest').onclick=()=>{choice=measurements(rounds().find(r=>r.workflow_id===round)).at(-1)?.session;show();};$('latest-iq').onclick=()=>{choice=measurements(rounds().find(r=>r.workflow_id===round)).filter(r=>r.experiment==='pair.iqraw').at(-1)?.session;show();};
$('plot').onerror=()=>{$('plot').hidden=true;$('metrics').textContent+=' · 结果图加载失败';};update();setInterval(update,5000);
})();
