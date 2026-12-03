"""Validated calibration requests. Text and model output never become Python code."""
import json
import math
import re

ALIASES = {
    'sq.s21_df': ('s21_df', 's21df', '双态读出'),
    'sq.s21_zpa2d': ('s21_zpa2d', 'zpa2d', 'qpa2d', '磁通二维'),
    'sq.s21': ('s21',),
    'sq.spectroscopy': ('spectroscopy', 'spectorscopy', 'spectrroscopy', '能谱'),
    'sq.iqraw': ('iqraw', 'iq'),
    'sq.piamp': ('piamp', 'rabi', 'π幅度'),
    'pi_half': ('pi_half', 'pihalf', 'π/2'),
    't2star': ('t2star', 't2*'),
    'sq.ramsey_df': ('ramsey_df', 'ramsey', '拉姆齐'),
    'sq.t1': ('t1',),
    'sq.t2_echo': ('t2_echo', 'echo', 't2', '回波'),
}
PARAMETERS = {'fread':'readout_frequency_hz','f10':'drive_frequency_hz',
              'biasz':'z_bias','bias_z':'z_bias','readin.zpa':'z_bias','z_bias':'z_bias',
              'piamp':'pi_amplitude','pi_amplitude':'pi_amplitude','pi_over_2_amplitude':'pi_over_2_amplitude'}
SCANS = {'frequency_center_hz','frequency_span_hz','frequency_points','amplitude_min','amplitude_max',
         'amplitude_points','delay_max_us','delay_points','zpa_min','zpa_max','zpa_points','detuning_hz'}
NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?'
NEGATION = r'不要|别再|别做|禁止|取消|不做|不测|不执行|不用|不需要|无需|暂不|先不|\b(?:do not|don.t|never|cancel|without)\b'


QUBIT_ID = r'q\d{1,3}(?:_\d{1,3})?'
QUBIT_MENTION = re.compile(r'(?<![a-z0-9_.])(?:q?\d{1,3}[_—-]+\d{1,3}|q\d{1,3})(?![a-z0-9_.-])')


def named_qubits(mentions):
    return list(dict.fromkeys('q' + re.sub(r'[_—-]+', '_', match[0].removeprefix('q'))
                              for match in mentions))


def validate_request(value):
    if not isinstance(value,dict) or set(value)-{'action','qubits','experiments','parameters','scan','shots','explanation','circuit'}:
        raise ValueError('指令包含未支持的字段')
    r=dict(action=value.get('action'),qubits=value.get('qubits',[]),experiments=value.get('experiments',[]),
           parameters=value.get('parameters',{}),scan=value.get('scan',{}))
    if r['action'] not in {'measure','calibrate','set','status','chat','stop','circuit'}:
        raise ValueError('不支持的操作')
    if not isinstance(r['qubits'],list) or len(r['qubits'])>64 or any(not isinstance(q,str) or not re.fullmatch(QUBIT_ID,q) for q in r['qubits']):
        raise ValueError('比特格式应为 q0 或 q1_5')
    if not isinstance(r['experiments'],list) or len(r['experiments'])>16 or any(t not in ALIASES for t in r['experiments']):
        raise ValueError('实验不在已接入目录中')
    if r['action']=='measure' and not r['experiments']:raise ValueError('请指定实验')
    for group,allowed in [('parameters',set(PARAMETERS.values())),('scan',SCANS)]:
        if not isinstance(r[group],dict) or set(r[group])-allowed:raise ValueError('未支持的参数或扫描字段')
        for key,v in r[group].items():
            if type(v) not in (int,float) or not math.isfinite(v):raise ValueError('数值必须有限')
            if key.endswith('frequency_hz') and not 0<v<20e9:raise ValueError('频率须在0～20 GHz内')
            if key.endswith('_points') and (type(v) is not int or not 2<=v<=1001):raise ValueError('点数应为2～1001的整数')
    if value.get('shots') is not None:
        n=value['shots']
        if type(n) is not int or not 256<=n<=10000:raise ValueError('shots应为256～10000的整数')
        r['shots']=n
    if r['action']=='circuit':
        from qcal_control.circuits import validate_circuit
        r['circuit']=validate_circuit(value.get('circuit'))
        if r['parameters'] or r['scan'] or r['experiments']:raise ValueError('Circuit cannot silently combine calibration operations')
        if r['qubits'] and r['qubits']!=r['circuit']['qubits']:raise ValueError('Circuit target mismatch')
        r['qubits']=r['circuit']['qubits']
    elif 'circuit' in value:raise ValueError('Circuit requires action=circuit')
    return r


def parse_request(text):
    from .conversation import validate_message
    validate_message(text)
    text=text.strip()
    if text.startswith('/circuit '):
        return validate_request({'action':'circuit','circuit':json.loads(text[len('/circuit '):])})
    text=text.lower()
    if re.search(r'为什么|怎么|如何|能不能|是否|[?？]',text):return None
    if re.fullmatch(r'(?:对q\d+(?:_\d+)?[，,\s]*)?(?:停|停止|暂停|stop|暂停校准)[。！!\s]*',text):return validate_request({'action':'stop'})
    if re.search(r'^(?:查看)?(?:状态|进度|status)$',text):return validate_request({'action':'status'})
    mentions = list(QUBIT_MENTION.finditer(text))
    qubits = named_qubits(mentions)
    if len(qubits)>1 and any(re.search(r'做|测|执行|设置|校准|制备|\b(?:run|measure|set|prepare)\b',text[a.end():b.start()]) for a,b in zip(mentions,mentions[1:])):
        raise ValueError('不同目标分别执行的指令请分开提交，避免交叉执行实验')
    if re.search(NEGATION,text):return None
    params={};covered=[]
    assignments=list(re.finditer(r'(?P<key>readin\.zpa|[a-z][a-z0-9_.]*)\s*(?:=|设置为?|设为|取|为)\s*(?P<number>'+NUMBER+r')\s*(?P<unit>ghz|mhz|hz)?',text))
    for m in assignments:
        key=PARAMETERS.get(m['key'])
        if not key:raise ValueError('未知参数：'+m['key'])
        if key in params:raise ValueError('同一条指令中参数重复，请明确最终值')
        n=float(m['number'])
        if key.endswith('frequency_hz'):
            n*= {'ghz':1e9,'mhz':1e6,'hz':1}.get(m['unit'],1e9)
        elif m['unit']:raise ValueError('幅度/偏置不能使用频率单位')
        params[key]=n;covered.append(m.span())
    remainder=text
    for a,b in reversed(covered):remainder=remainder[:a]+' '*(b-a)+remainder[b:]
    if re.search(r'[a-z][a-z0-9_.]*\s*(?:=|设置为|设为)',remainder):raise ValueError('无法解析参数数值')
    from .circuit_service import parse_circuit
    circuit=parse_circuit(text,qubits)
    if circuit:
        if params:raise ValueError('请先单独设置参数，再执行线路；参数未被忽略，也未执行门')
        shots=re.search(r'(\d+)\s*shots?',remainder)
        if shots:circuit['shots']=int(shots[1])
        return validate_request({'action':'circuit','circuit':circuit})
    found=[];occupied=[]
    for tool,aliases in ALIASES.items():
        for alias in aliases:
            pattern=(r'(?<![a-z0-9_])'+re.escape(alias)+r'(?![a-z0-9_])') if alias[0].isascii() else re.escape(alias)
            for m in re.finditer(pattern,remainder):
                if any(m.start()<b and m.end()>a for a,b in occupied):continue
                found.append((m.start(),tool));occupied.append(m.span())
    experiments=[tool for _,tool in sorted(found)]
    if re.search(r'respon[cs]e|fread|f10|bias_?z|readin\.zpa',remainder):return None
    if re.search(r'\d+\s*(?:v|伏|dbm|db|ns|us|μs|度|rad)\b',remainder):return None
    scan={}
    f=re.search('('+NUMBER+r')\s*(?:～|~|到|至|—|-)\s*('+NUMBER+r')\s*(ghz|mhz|hz)',remainder)
    if f:
        lo,hi=float(f[1]),float(f[2]);factor={'ghz':1e9,'mhz':1e6,'hz':1}[f[3]]
        if not 0<lo<hi:raise ValueError('频率范围需从小到大')
        scan.update(frequency_center_hz=round((lo+hi)/2*factor),frequency_span_hz=round((hi-lo)*factor))
    count=re.search(r'(\d+)\s*点',remainder)
    if count:scan['frequency_points']=int(count[1])
    shots=re.search(r'(\d+)\s*shots?',remainder)
    action='calibrate' if re.search(r'全流程|全部校准|完整校准',text) else ('measure' if experiments else ('set' if params else None))
    if action is None:return None
    return validate_request(dict(action=action,qubits=qubits,experiments=experiments,parameters=params,scan=scan,
                                 **({'shots':int(shots[1])} if shots else {})))


def decode_model_request(message):
    calls=message.get('tool_calls')
    if calls:
        if len(calls)!=1 or calls[0].get('function',{}).get('name')!='calibration_request':raise ValueError('模型应只返回一条校准指令')
        value=json.loads(calls[0]['function']['arguments'])
    else:
        content=message.get('content','')
        if not isinstance(content,str):raise ValueError('模型没有返回可解析指令')
        value=json.loads(content)
    explanation=value.pop('explanation','')
    if not isinstance(explanation,str) or len(explanation)>16000:raise ValueError('无效说明')
    return validate_request(value),explanation


def interpret(policy,text,context):
    prompt='你是本地量子校准助手。将用户请求转成一个JSON对象，字段action(measure/calibrate/set/status/chat/stop/circuit)、qubits(例如q1_5)、experiments、parameters、scan、explanation。实验只能从给定目录选，参数频率统一Hz，用户f10/fread不写单位时为GHz；biasz是ReadIn.zpa平台幅度。普通问题action=chat且不执行。未知或歧义请用chat解释需要什么信息。单次请求不扩展为全流程。绝不能声称未执行的实验已完成。量子线路或制备态使用action=circuit及circuit对象，内含qubits、gates列表（每项gate大写、qubits、可选angle_rad）、可选shots、bases与profile。支持I X Y Z H S SDG T TDG RX RY RZ VZ CZ CX CNOT SWAP。单比特RX/RY/RZ角度单位rad；CZ需要已验证profile，不要虚构profile。不要输出原始数据、密钥或内部思考，只提供简短决策说明。'
    schema_context=dict(context,experiments=list(ALIASES),parameter_keys=sorted(set(PARAMETERS.values())),scan_keys=sorted(SCANS))
    payload=policy._payload([{'role':'system','content':prompt+'\n上下文：'+json.dumps(schema_context,ensure_ascii=False)},
                             {'role':'user','content':text}],policy.chat_max_new_tokens)
    if policy.provider=='openai':payload['response_format']={'type':'json_object'}
    message=policy._complete(payload)
    request,explanation=decode_model_request(message)
    explicit = named_qubits(QUBIT_MENTION.finditer(text.lower()))
    if explicit and request['action'] not in {'chat','status','stop'} and set(explicit)!=set(request['qubits']):
        raise ValueError('模型返回的目标与用户指定比特不一致，未执行')
    reject_denied_actions(text,request)
    return request,explanation


def reject_denied_actions(text,request):
    """A model cannot re-authorize an operation explicitly negated by the user."""
    if request['action'] in {'chat','status','stop'}:return
    clauses=re.split(r'[，,;；。]',text.lower())
    negative=[c for c in clauses if re.search(NEGATION,c)]
    if not negative:return
    positive=[c for c in clauses if c not in negative and re.search(r'做|测|执行|设置|校准|制备|=|\b(?:run|measure|set|prepare)\b',c)]
    denied=set()
    for tool,aliases in ALIASES.items():
        if any(re.search((r'(?<![a-z0-9_])'+re.escape(alias)+r'(?![a-z0-9_])') if alias[0].isascii() else re.escape(alias),c) for alias in aliases for c in negative):
            denied.add(tool)
    if not positive or denied.intersection(request['experiments']) or request['action']=='circuit':
        raise ValueError('请求包含明确否定，模型返回的操作未执行；请单独说明需要执行的步骤')
    if request['action']=='calibrate' and any('校准' in c for c in negative):
        raise ValueError('全流程校准被用户否定，未执行')
    if request['parameters'] and any(any(key in c for key in PARAMETERS) for c in negative):
        raise ValueError('参数操作被用户否定，未执行')
