# SQ/CZ 共用 broker：独占点交替与后续同步编译边界

2026-11-04。此模块不启动测量、不连接服务、不调整 Registry，不自动授权 CZ。保留现有默认串行入口；需要明确的批次 opt-in 和 CZ 目标授权。离线测试通过不证明并行物理质量或实际提速。

## 最小集成选择

先把 CZ 单点交给当前 SQ broker，在已保存的 SQ 事务边界独占交替。SQ 同步组仍由原编译器合成；CZ 点使用原 CZ 原生编译器和原始 RunStore。两者永远不会同时向 Hardware Manager 提交，`synchronous_sq_cz_tasks=0`。没有选择两个独立运行器各占整机锁，也不删除或绕过锁。

`qmagent.mixed_broker` 只负责私有本地文件 IPC。主协调器负责 `parallel_acquisition.py` 与 `batch/run_parallel_chip_batch.py` 的 opt-in hook；CZ 端负责 `qcal_control.cz_acquisition_bridge` 与 runner/workflow 可选 executor。此任务只新增 mixed 模块、测试和本文，不编辑上述共享文件。

在原 broker 的 `_serve` 线程取得实际 root lease 后，由 factory 创建一次：

```python
service = FileQueueService(
    queue_root, owner_epoch=fresh_worker_uuid, project_root=root,
    root_lease=root_lease, heartbeat_ttl_s=30.,
)
# callback 由 CZ bridge 提供，绑定同一 root_lease 和批次范围：
service.serve_one(handler)  # handler(canonical_request) -> saved_receipt
```

factory/close 均在原 root lease 生命周期内；空闲轮询或每 SQ group 后最多处理一个 CZ 点，避免任一方饥饿。不得另开硬件 dispatcher。`service.close()` 只关闭接入、停文件心跳并创建不可变 closed.json，保留所有已入队/已认领/失败记录，不释放外部 root lease。

CZ 端注入 `FileQueueClient(queue_root, owner_epoch=published_epoch, timeout=120.).submit_point`。此 callable 返回保存回执，不返回 IQ，不传递/pickle Sequence。broker 校验输入并重新编译。原始双端 IQ 只写原 run 目录，既有分析与训练来源不变。

## 跨端契约

请求严格为：

```text
schema_version = cz-broker-point-v1
run = 位于 project/data/gate-calibrations 内的已准备绝对目录
index = 下一未保存点的整数索引
checksums = {plan.json: SHA256, snapshot.json: SHA256}
point_sha256 = UTF8 JSON(sort_keys, compact separators, no NaN) 的 SHA256
qubits = 原计划的有序双端列表
coupler = 原计划 coupler/context_coupler/CZ profile；纯 IQ 可以为 null
shots = 原计划值（当前 broker 范围256..1000）
native_options = {correctX: false, correctZ: false}
execution_mode = exclusive_interleaved
```

成功回执为 `{status:saved, run, index, task_id, raw_sha256, execution_mode:exclusive_interleaved}`。

IPC 包装另外保存 UUID/owner_epoch，不污染 CZ 请求。run/index 的持久化 reservation 在同一 spool/epoch 内只能创建一次。请求状态为 pending → claim → saved/failed；claim 后崩溃或丢回复不自动重排。超时不取消原任务、不换 UUID 重发，保留同一请求供人工检查。即使 handler 已保存原数据但回复失败，也不制造成功回执或重复采集。

唯一提交者必须依次完成：范围/授权/全部来源 SHA 校验、按源编译、实际 root lease 和未知任务复核、原生提交（零重试）、双端 IQ 与 native-task receipt/sidecar/RunStore 保存、最后释放 durable guard，才返回 saved。客户端再次核验原始文件与记录；CZ bridge 继续核对联合 shape、shots、finite、侧文件及任务身份。任何未知 native 或保存异常触发主 broker 全局停止。文件哈希不替代物理验收。

## 所有者身份与关闭

owner.json 绑定 epoch、PID、OS 进程创建身份、root/.lock 路径、project root、心跳 TTL。构造和服务时检查传入 lease 的实际打开 handle 指向 root/.lock；这不是跨进程授权凭证。spool 应留在私有批次目录，不能公开为任意用户提交队列。

独立纯文件线程每秒刷新 heartbeat.json，长 CZ 点期间也持续，默认30秒 TTL。客户端核对 OS PID 创建身份、epoch 和有效心跳；关闭、进程退出、PID复用或心跳过期只拒绝继续，不自动重排。已保存回执在 owner 关闭后仍可按原始来源验证。既有 worker 不热加载新模块。

主批次 opt-in 还必须绑定 R1=ADC_LQ4140 的明确 qubit/coupler 清单和有效配置；不能根据队列的存在扩大目标范围。R2/R3/R4 的 SQ 归属仍归主协调器控制。

## 真正同步混合的后续边界

| 资源 | 必须保留的约束 |
|---|---|
| XY / readout LO | 同物理源要求一致；SQ扫描patch必须纳入。共享IF方案只在既有完整资格范围使用，不猜带宽，不将旧SQ资格自动推广到CZ。 |
| Z DAC | 共享同板可用不同lane，但两端与coupler所有物理lane不能冲突；板上触发与校正上下文必须共同绑定。 |
| Trigger / timing | 共同触发域和已加载状态；拼控制片段后统一有保护读出。不能拼两个已经附带独立读出的Sequence。保持路内等待与原生support语义。 |
| snapshot / amplifier | 同名设备全快照一致、放大器集合一致、冻结wiring一致；不同上下文不以last-writer覆盖。 |
| ADC | CZ两端的共同采样窗/adc_start与readout LO兼容；SQ不能另占这个ADC。多音解调、幅度余量及并行串扰仍需独立验证。 |
| native flags | CZ显式关闭correctX/correctZ，SQ旧默认须查明并固定；未知/不同选项不允许同步。 |
| results | CZ保留原shot顺序与两端联合IQ；不能把两个SQ边缘人口当联合测量。所有成员结果先校验再交付。 |

后续同步编译需要从 SQ `_controls` 与 CZ `native_requests` 构建控制片段，共同右对齐并只附一次 readout；目前两个编译器均自己附读出，不能直接合并。不得将 admission通过、时分交替或一次单路质量通过写成同native混合质量已验收。

## 离线验证

新测试 `test_mixed_broker.py` 覆盖真实spawn跨进程唯一入队、epoch/PID/lease/心跳/close、源改变、丢回复不重发，以及与真实CZ bridge请求/保存回执合同。

验证命令只运行离线测试；联调入口和真机启用仍由原协调器审批/授权与实际回执决定。
