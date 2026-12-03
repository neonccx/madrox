/* Live progress refreshes independently of historical analysis and plots. */
(()=>{
const box=document.querySelector('#collection'),title=document.querySelector('#collection-title'),counts=document.querySelector('#collection-counts'),health=document.querySelector('#collection-health'),body=document.querySelector('#collection-rows'),button=document.querySelector('#collection-refresh');
const labels={prepared:'排队',running:'执行中',failed:'失败',needs_review:'待复核',calibration_succeeded:'粗校准成功',completed:'已结束',blocked:'已阻塞',stopped:'已停止',unavailable:'暂不可用',unconfigured:'未选择批次'};
const phases={preflight:'前置检查',cz:'CZ 校准',queued:'等待开始'};
const experiments={'joint-iq':'联合 IQ 参考','pair.iqraw':'联合 IQ 参考','pair.cz_diabatic_map':'CZ 参数扫描','pair.cz_phase':'条件相位','pair.cz_local_phase':'局部相位补偿','pair.cz_validate':'独立复测','pair.cz_irb':'交错 RB'};
const id=value=>String(value||'').replace(/_/g,'-');
const date=value=>value?new Date(value).toLocaleString('zh-CN',{hour12:false}):'尚无保存点';
function reason(value){
 const messages={
  'Current joint SQ preparation/readout reference failed; CZ is not submitted':'当前联合态制备／读出参考未通过；未提交 CZ 扫描。',
  'Current frequency hypothesis is nonlinear or outside +/-6MHz maintenance window':'当前频率检查呈非线性，或所需修正超出 ±6 MHz 维护范围。',
  'Current Ramsey requires complete data and separated fresh references':'当前 Ramsey 数据或新读出参考不满足分析条件。'
 };
 return messages[value]||value||'—';
}
function stageName(value){
 if(!value)return '';
 if(experiments[value])return experiments[value];
 return value.replace(/^ramsey-/, 'Ramsey 检查 · ').replace(/^frequency-check-/, '频率复核 · ').replace(/^frequency-recheck-/, '频率复测 · ');
}
function node(tag,value){const n=document.createElement(tag);n.textContent=value??'';return n;}
let busy=false;
async function refresh(){
 if(busy)return;busy=true;button.disabled=true;
 const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),7000);
 try{
  const response=await fetch('/cz-collection-status',{cache:'no-store',signal:controller.signal});
  if(!response.ok)throw Error('HTTP '+response.status);
  const data=await response.json(),c=data.counts||{};
  title.textContent='当前采集批次 · '+(labels[data.status]||data.status||'未知')+(data.status==='running'&&data.active_coupler?' · '+id(data.active_coupler):'');
  counts.textContent=`目标 ${data.target_count??0} · 排队 ${c.prepared||0} · 执行中 ${c.running||0} · 失败 ${c.failed||0} · 待复核 ${c.needs_review||0} · 完整流程 ${data.full_flow_completed||0} · 粗校准成功 ${data.successful_count||0}`;
  health.textContent=`${data.batch||''} · 最近核对 ${new Date().toLocaleTimeString('zh-CN')} · 每 4 秒刷新。`+(data.status==='running'&&!data.worker_alive?' 批次标为运行中，但未检测到对应进程，请核查。':'')+' 前置检查有数据不代表 CZ 扫描已开始；完整流程包含独立复测和交错 RB。';
  box.classList.toggle('collection-warning',data.status==='blocked'||data.status==='running'&&!data.worker_alive||data.status==='completed'&&(c.failed||0)>0);
  body.replaceChildren();
  for(const row of [...(data.rows||[])].sort((a,b)=>(b.status==='running')-(a.status==='running'))){
   const tr=node('tr'),cell=node('td');
   const link=node('a',id(row.coupler));link.href='/gates?'+new URLSearchParams({coupler:row.coupler,...(row.workflow_id?{workflow:row.workflow_id}:{})});cell.append(link);
   const status=node('td'),badge=node('span',labels[row.status]||row.status);badge.className='badge '+row.status;status.append(badge);
   const detail=node('td',reason(row.reason));detail.title=row.reason||'';
   tr.append(cell,status,node('td',(phases[row.phase]||row.phase||'')+(row.stage?' · '+stageName(row.stage):'')),node('td',`${row.completed_points??0} / ${row.expected_points??'—'}`),node('td',date(row.last_saved_at)),detail);
   body.append(tr);
  }
 }catch(error){health.textContent='实时进度刷新失败：'+error.message+'。保留上次数据，不代表采集已停止；稍后自动重试。';box.classList.add('collection-warning');}
 finally{clearTimeout(timer);busy=false;button.disabled=false;}
}
button.addEventListener('click',refresh);refresh();setInterval(refresh,4000);
})();
