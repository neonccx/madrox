"""Interactive, human-labelled cloud acquisition through the Agent entry point."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from .cloud_session import CloudSession, DEFAULT_ROOT
from .full_route import CLOUD_TOOLS as TOOLS
from .training_contract import NEXT_ACTIONS

ALIASES = {tool.removeprefix('sq.'): tool for tool in TOOLS}
ALIASES.update(power2d='sq.s21_power2d', zpa2d='sq.s21_zpa2d', rabi='sq.piamp',
               ramsey='sq.ramsey_df', echo='sq.t2_echo', iq='sq.iqraw')
HELP = """真机人工采集模式（不会调用模型代替人工标注）
/new MQ02_Q0          新建指定设备与比特的会话
/run                 显示实验列表
/run s21             准备实验，查看任务数后确认提交
/run all             十阶段基础路线；初始IQ与独立IQ复测分批，XEB可选
/review              人工依次填写五项判断并导出训练JSON
/review-file         导入本会话human_review.json中填写的判断
/model-review        用已配置GPT-6-Astra生成伪标签，单独保存dataset_model
/teacher on|off      每次实验后由模型给出判断；仍需逐实验确认费用
/status              查看状态和本地路径
/resume 会话目录名    恢复待审核与已接受参数，不自动重提任务
/abandon             记录并结束未完整返回的采集，不生成训练标签
/quit                保存并退出；云端已提交任务不会被取消
"""


def select_tool(text: str) -> str:
    tool = ALIASES.get(text.lower(), text)
    if tool not in TOOLS:
        raise ValueError("实验名称无效")
    return tool


def human_review(session: CloudSession, read=input):
    if not session.pending:
        raise ValueError("没有待判断实验")
    print("原始数据和分析路径：", session.pending)
    analysis = session.pending / "analysis.json"
    if not analysis.exists():
        raise ValueError("本次采集不完整；先检查云端任务，使用 /abandon 记录结束")
    value = json.loads(analysis.read_text())
    print(json.dumps({k: v for k, v in value.items() if k not in {"curve", "grid", "quadratures"}}, ensure_ascii=False, indent=2))
    success = read("1. 校准是否成功？[y/n]：").strip().lower()
    if success not in {"y", "n", "yes", "no", "是", "否"}:
        raise ValueError("请输入y或n")
    updates = json.loads(read("2. 接受的参数JSON，无更新填 {}：").strip() or "{}")
    reason = read("3. 判断原因：").strip()
    print("下一动作：", ", ".join(sorted(NEXT_ACTIONS)))
    action = read("4. 下一动作类型：").strip()
    if action == "finish":
        experiment = "FINISH"
    elif action in {"escalate_human", "discard_record"}:
        experiment = "ESCALATE_HARDWARE_REVIEW"
    else:
        experiment = select_tool(read("   下一实验（如rabi、ramsey）：").strip())
    scan = json.loads(read("5. 下一实验参数JSON，默认填 {}：").strip() or "{}")
    session.review({"calibration_success": success in {"y", "yes", "是"}, "calibrated_parameters": updates,
                    "calibration_reason": reason, "next_action": action,
                    "next_experiment": experiment, "next_experiment_parameters": scan})
    print("人工答案、更新参数和训练JSON已保存：", session.directory / "dataset")


def run_one(session, tool, scan=None, read=input, teacher=False):
    scan = scan if scan is not None else json.loads(read("扫描参数JSON（回车使用默认值）：").strip() or "{}")
    prepared = session.prepare(tool, scan)
    plan = prepared["plan"]
    print(f"{session.target} {tool}：{len(plan)}个任务，每任务{prepared['shots']} shots。")
    print("参数：", prepared["parameters"], "扫描：", prepared["scan"])
    estimated = (5 + 0.005 * prepared["shots"]) * len(plan)
    print(f"按标准倍率估算共{estimated:.2f}元；实际费用须乘设备计费倍率。")
    if read("确认波形、范围与费用后输入RUN：").strip().upper() != "RUN":
        print("已取消，未提交。")
        return False
    directory = session.execute(prepared)
    print("采集和分析完成：", directory)
    if (directory / "plot.png").exists():
        print("实验结果图：", directory / "plot.png")
        print("幅度/相位数据：", directory / "response.csv")
    if teacher:
        from .cloud_teacher import model_review
        model_review(session)
        print("模型伪标签已保存dataset_model；未经人工复核。")
    else:
        human_review(session, read)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--target", help="例如MQ02_Q0；只拉取参数，不自动测量")
    args = parser.parse_args(argv)
    session = None
    teacher = False
    print(HELP)
    if args.target:
        session = CloudSession.connect(args.root, args.target)
        print("本地会话：", session.directory)
    while True:
        try:
            text = input("Cloud ❯ ").strip()
            parts = shlex.split(text)
            if not parts:
                continue
            command, *values = parts
            if command in {"/quit", "/exit"}:
                if session:
                    session.save()
                return 0
            if command == "/help":
                print(HELP)
            elif command == "/teacher":
                if values not in (["on"], ["off"]):
                    raise ValueError("用法：/teacher on 或 /teacher off")
                teacher = values == ["on"]
                print("教师模型伪标签模式：", teacher, "；模型标签不属于人工真值。")
            elif command == "/new":
                if len(values) != 1:
                    raise ValueError("用法：/new MQ02_Q0")
                if session and session.pending:
                    raise ValueError("先完成/review或/abandon，防止丢失未完成工作")
                session = CloudSession.connect(args.root, values[0])
                print("本地会话：", session.directory)
            elif command == "/resume":
                if len(values) != 1 or (session and session.pending):
                    raise ValueError("用法：/resume 会话目录名；先处理当前待审核记录")
                session = CloudSession.resume(args.root, values[0])
                print("已恢复：", session.directory, "；保留原参数快照，请考虑设备漂移。")
            elif session is None:
                print("先输入 /new MQ02_Q0")
            elif command == "/status":
                print("目标：", session.target, "目录：", session.directory, "待判断：", session.pending)
            elif command == "/review":
                human_review(session)
            elif command == "/model-review":
                from .cloud_teacher import model_review
                print(json.dumps(model_review(session), ensure_ascii=False, indent=2))
            elif command == "/review-file":
                if not session.pending:
                    raise ValueError("没有待判断实验")
                session.review(json.loads((session.pending / "human_review.json").read_text()))
                print("人工判断已导出")
            elif command == "/abandon":
                if not session.pending:
                    raise ValueError("没有待结束实验")
                from .cloud_session import write_json
                reason = input("结束原因（云端任务需自行核对）：").strip()
                if not reason:
                    raise ValueError("原因不能为空")
                write_json(session.pending / "abandoned.json", {"reason": reason, "source": "human"})
                request = json.loads((session.pending / "request.json").read_text())
                session.history.append({"experiment": request["tool"], "status": "abandoned", "reason": reason,
                                        "raw_reference": str(session.pending.relative_to(session.directory))})
                session.pending = None
                session.save()
            elif command == "/run":
                if not values:
                    print("\n".join(f"{name:14s} {tool}" for name, tool in ALIASES.items()))
                    continue
                if values == ["all"]:
                    session.start_full_route()
                    if session.history and "label" in session.history[-1]:
                        label = session.history[-1]["label"]
                        tool, scan = label["next_experiment"], label["next_experiment_parameters"]
                    else:
                        tool, scan = session.route.context()['next_experiment'], {}
                    while tool in TOOLS and run_one(session, tool, scan, teacher=teacher):
                        label = session.history[-1]["label"]
                        tool, scan = label["next_experiment"], label["next_experiment_parameters"]
                    print("闭环已停止；人工finish为会话声明，不等于独立门质量验收。")
                elif len(values) == 1:
                    run_one(session, select_tool(values[0]), teacher=teacher)
                else:
                    raise ValueError("用法：/run s21 或 /run all")
            else:
                print("未知命令，输入/help")
        except EOFError:
            if session:
                session.save()
            return 0
        except KeyboardInterrupt:
            print("已中断；数据保留。已提交云端任务不会自动取消。")
        except Exception as error:
            # Avoid dumping HTTP headers/credential-bearing exception bodies.
            if isinstance(error, (ValueError, NotImplementedError)):
                print("错误：", error)
            else:
                print("错误类型：", type(error).__name__, "；已保存数据保留，请检查本地任务记录。")


if __name__ == "__main__":
    raise SystemExit(main())
