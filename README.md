# Stouch G-i 手套 SDK

发行包 **2.3.22** · Python SDK **2.5.21** · 上位机 **2.2.22**。本仓库根目录对应用户发行包的 `src/`，包含 Python SDK、上位机源码、示例、MANO/HAND2mm 手模和配套 PyArmor 运行时。

## 更新内容

- 实时视口右上角可开始录制、停止并保存，也可按空格切换。录制文件保存在 `data/keypoints_21_bimanual/`。掉线或预热中的手标记为缺失，两手都没有有效数据时暂停写帧。
- 新增四指并拢标定。并指贴合补偿在手指弯曲时逐渐减弱。修复并指引导图缺失、保存标定返回后解算进程退出的问题。
- Windows 用户包压缩后约 70 MiB。桌面和回放程序共用 `_internal/`，请完整解压到可写目录后启动。兼容的旧标定可以继续使用，如需并指补偿请重新采集该步骤。

## 安装和离线验证

在仓库根目录使用 64 位 CPython 3.10。Windows 的 `requirements.txt` 包含上位机依赖。Linux x86-64 和 ARM64 的离线解算使用 `requirements-sdk.txt`。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -c "import sdk; print(sdk.get_version(), sdk.__file__)"
.\.venv\Scripts\python -m examples.mano_pose rest
```

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-sdk.txt
.venv/bin/python -m examples.mano_pose rest
```

`rest` 在无需手套和标定的情况下输出左右手各 21 个中性关键点和 778 个网格顶点的计数。请保留 PyArmor 运行时，以及 `assets/hand/` 下的左右手 HAND2mm NPZ 和 MANO PKL。资源的使用和分发条件见 `assets/hand/LICENSE.txt`。

Windows 在虚拟环境中运行 `python main.py` 可进入上位机。兼容旧 MANO/HAND2mm 标定可继续用于同手别、同佩戴条件。使用 Friston 标定或需要补齐动作采样时，在本版上位机重新标定。自适应实时视图左上角可切到“原始 IMU 曲线”，按手别查看 16 个物理通道最近 10 秒的 W、X、Y、Z。只需看 ADC 或可用的 N 值时，可在启动选择器勾选“仅看压力”。

运行 `python -m examples.raw_imu demo --frames 100 --queue-size 8 --delay-ms 50` 可在无手套时观察慢消费者的丢帧计数。完整的命令参数见 `python -m examples.raw_imu --help`。

## 采集和解算

- 原始采集使用 `sdk.open_raw_glove("right")`。调用 `read(timeout=...)` 返回物理 IMU 顺序的 16 个 XYZW 四元数和有效掩码，无需佩戴标定。
- 姿态后处理使用 `sdk.open_pose_processor("right", calibration)`。对同一只手按采集顺序调用 `process(raw)`，通过 `KeypointFrame.joints_m` 读取腕部相对的 21 个米制关键点。
- 同时需要姿态和触觉的应用可使用 `sdk.open_glove()` 或 `sdk.open_bimanual()`，从实时帧读取 `joints_raw_m`、`joints_smoothed_m`、`tactile_adc` 和 `force_n`。实时连接和姿态处理器均可用 `mesh_vertices_m` 读取最新网格。原始采集、协议、压力与力值换算、佩戴标定及压力标定提供可读 Python 源码。MANO/HAND2mm 姿态后处理模块使用 PyArmor 保护，运行时随包提供。

所有固件共用压力参数回退。设备参数缺失或格式不兼容时，SDK 按五指和手掌的默认斜率换算牛顿值，帧的 `force_source` 为 `reference`。手动空载基线优先，未采集时使用 ADC 2048。有效设备参数的来源为 `device`。设备差分参数需要当前连接的实测空载基线。绝对力值精度需用已知载荷验证。

[原始采集与异步处理示例](examples/raw_imu.py) · [骨架与网格示例](examples/mano_pose.py)
