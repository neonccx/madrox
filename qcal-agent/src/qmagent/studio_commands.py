"""Limited experiment CLI commands for the shared browser workspace (no OS shell)."""
import json
import re
from .conversation import validate_message

HELP='''网页 CLI 与图形模式共用当前参数、任务队列和数据目录。
直接输入自然语言实验指令，或使用：
/status             当前芯片、模型、任务与保存路径
/model              模型检测状态
/experiments        已接入实验与量子门
/history            最近对话与决策
/run iqraw          对已选比特执行一次实验
/run q1_5 iqraw      显式指定比特与实验
/auto q1_5          全流程校准；/auto all 按顺序校准全部比特
/circuit JSON       执行门序列
/dataset on|off     切换训练投影
/stop               保存并停止当前任务
/gui                返回图形模式
密钥使用本机 CLI 的 /key 隐藏录入。网页 CLI 不执行操作系统命令。
本机 CLI：双击 D:/bishe/start-agent.cmd，再输入 /web 打开配套网页。'''
READ={'/help','/status','/model','/experiments','/history'}
from .natural_requests import QUBIT_MENTION

QUIBIT = r'(?:q?\d{1,3}[_-]\d{1,3}|q\d{1,3})'


def prepare(workspace,text,qubit=None):
    validate_message(text)
    if qubit is not None and qubit not in workspace.discovery['hardware']['qubits']:
        raise ValueError('当前芯片未发现所选比特')
    if not text.startswith('/'):return 'execute',text
    command,_,args=text.partition(' ');args=args.strip()
    if command in READ:
        if args:raise ValueError(command+' 不接受附加参数')
        return 'read',command
    if command in {'/stop','/pause'}:
        if args:raise ValueError('/stop 不接受附加参数')
        return 'stop',None
    if command=='/dataset':
        if args not in {'on','off'}:raise ValueError('用法：/dataset on|off')
        return 'dataset',args=='on'
    if command=='/circuit':return 'execute',text
    if command in {'/run','/auto'}:
        if command=='/run' and not args:raise ValueError('用法：/run iqraw 或 /run q1_5 iqraw')
        full=command=='/auto' or args=='all'
        target=qubit or workspace.current_qubit
        if full:
            if args=='all':
                hardware = workspace.discovery['hardware']
                targets = hardware['qubits'] if hardware['synthetic'] else hardware['acquisition_qubits']
            elif command=='/run':targets=[target] if target else []
            elif args:
                if not re.fullmatch(QUIBIT+r'(?:[,，、\s]+'+QUIBIT+r')*',args):raise ValueError('/auto 请指定比特或 all')
                targets=re.split(r'[,，、\s]+',args)
            else:targets=[target] if target else []
            if not targets:raise ValueError('请先选择或指定比特')
            return 'execute','对'+'、'.join(targets)+'做全流程校准'
        if QUBIT_MENTION.search(args.lower()):return 'execute','做'+args
        if not target:raise ValueError('请先选择或指定比特')
        return 'execute','对'+target+'做'+args
    if command=='/key':raise ValueError('请在本机 CLI 使用 /key 隐藏录入密钥，不要在网页对话中粘贴密钥')
    raise ValueError('网页 CLI 未支持此命令；输入 /help 查看可用命令')


def apply(workspace,mode,payload,qubit=None):
    if mode=='execute':return workspace.handle(payload)
    if mode=='stop':
        workspace.record('user','/stop');workspace.request_stop();return workspace.snapshot()
    if mode=='dataset':
        workspace.set_training(payload);return workspace.snapshot()
    if payload=='/help':message=HELP
    elif payload=='/model':message=json.dumps(workspace.discovery['model'],ensure_ascii=False,indent=2)
    elif payload=='/experiments':
        from .natural_requests import ALIASES
        from qcal_control.circuits import gate_catalog
        message='实验：\n'+'\n'.join(ALIASES)+'\n\n量子门：\n'+json.dumps(gate_catalog(),ensure_ascii=False,indent=2)
    elif payload=='/history':
        message='\n'.join(e['time']+' ['+e['kind']+'] '+e['text'][:500] for e in workspace.events[-20:])
    else:
        snapshot=workspace.snapshot();hardware=workspace.discovery['hardware']
        message=json.dumps(dict(chip=hardware['chip'],backend=hardware['backend'],synthetic=hardware['synthetic'],
            model=workspace.discovery['model'],busy=snapshot['busy'],selected_qubit=qubit,
            current_qubit=snapshot['current_qubit'],directory=snapshot['directory'],session=snapshot['session'],
            generate_training=snapshot['generate_training']),ensure_ascii=False,indent=2)
    workspace.record('user',payload)
    workspace.record('assistant',message)
    return workspace.snapshot()


def dispatch(workspace,text,qubit=None):
    return apply(workspace,*prepare(workspace,text,qubit),qubit=qubit)
