# FPGA Jiangsu Football Analysis System

本仓库整理了“基于 FPGA 的苏超足球赛事分析系统”核心源码，包含上位机实时分析程序与配套的 FPGA 视频采集/传输工程。

## 项目简介

本项目面向苏超足球赛事场景，构建了一套基于 FPGA 前端采集与上位机智能分析协同的实时分析系统。系统以前端 OV5640 摄像头和 ZYNQ/FPGA 平台完成视频采集、缓存与 UDP 传输，在上位机侧结合 YOLOv8 与 ByteTrack 实现球员、守门员、裁判和足球的检测跟踪，并提供轨迹显示、状态面板、日志输出与可视化交互界面，可用于课程设计、算法验证、软硬件协同开发及赛事分析演示。

## 仓库结构

```text
host_app/
  ui_enhanced.py
  ui_backup_yolov7.py
  ui_enhanced_lite.py
  ui_yolov8.py
  requirements.txt
  models/
docs/
  CODE_STATS.md
  增强版使用说明.md
  升级说明.md
  故障排查.md
  项目简介.md
  CODE_STATS.md
fpga/42_ov5640_udp_pc/
  rtl/
  doc/
  prj/
    ov5640_udp_pc.xpr
    ov5640_udp_pc.srcs/
```

## 上位机运行

1. 安装 Python 依赖：

```bash
cd host_app
pip install -r requirements.txt
```

2. 将检测模型放到 `host_app/models/football-player-detection.pt`。

3. 启动界面：

```bash
cd host_app
python ui_enhanced.py
```

轻量版入口：

```bash
cd host_app
python ui_enhanced_lite.py
```

也可以运行：

```bash
cd host_app
python ui_yolov8.py
```

## FPGA 工程说明

- 工程入口：`fpga/42_ov5640_udp_pc/prj/ov5640_udp_pc.xpr`
- 主要 RTL：`fpga/42_ov5640_udp_pc/rtl/`
- Vivado 源定义：`fpga/42_ov5640_udp_pc/prj/ov5640_udp_pc.srcs/`

## 未纳入仓库的内容

- 模型权重：如 `*.pt`
- 数据集、测试视频、压缩包
- Vivado 生成产物：如 `runs/`、`cache/`、`gen/`、`hw/`
- Python 虚拟环境与 IDE 配置

## 依赖与许可说明

- 上位机检测依赖 `ultralytics` 与 `supervision`
- 完整增强版额外依赖 `transformers`、`umap-learn`、`scikit-learn`
- 打包时仅保留本项目源码与说明文件，未附带第三方模型权重
