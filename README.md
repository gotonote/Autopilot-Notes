<div align="center">

# 🚗 自动驾驶笔记 Autopilot Notes

> **系统性学习自动驾驶技术的开源知识库** ｜ 基础、硬件、定位三大章节，内置可交互演示

<p align="center">

[![Stars](https://img.shields.io/github/stars/gotonote/Autopilot-Notes?style=flat-square&logo=github&label=Stars&color=gold)](https://github.com/gotonote/Autopilot-Notes)
[![Forks](https://img.shields.io/github/forks/gotonote/Autopilot-Notes?style=flat-square&logo=github&label=Forks&color=9cf)](https://github.com/gotonote/Autopilot-Notes/fork)
[![Contributors](https://img.shields.io/github/contributors/gotonote/Autopilot-Notes?style=flat-square&logo=github&label=Contributors&color=orange)](https://github.com/gotonote/Autopilot-Notes/graphs/contributors)
[![License](https://img.shields.io/github/license/gotonote/Autopilot-Notes?style=flat-square&label=License&color=blue)](./LICENSE)
[![最近更新](https://img.shields.io/github/last-commit/gotonote/Autopilot-Notes?style=flat-square&label=最近更新)](https://github.com/gotonote/Autopilot-Notes/commits/main)

</p>

**[🌐 在线阅读](https://gotonote.github.io/Autopilot-Notes/)** · **[📖 基础](#-基础)** · **[📡 硬件](#-硬件)** · **[🛰️ 定位](#-定位)** · **[🛠️ 本地运行](#-本地运行交互站点)**

</div>

---

## 📋 仓库简介

随着各大科技公司积极布局，**自动驾驶**成为新的技术风口。本仓库旨在系统性总结和分享自动驾驶技术方案，帮助开发者从入门到进阶全面掌握相关知识。

除了 Markdown 笔记，仓库还在 [`demo/`](./demo/) 中提供了基于 **VitePress** 的交互式文档站点，把坐标系变换、相机投影、卡尔曼滤波、传感器覆盖范围、多传感器融合定位等抽象内容做成可以直接拖动参数的交互演示。

---

## 🧭 章节导航

### 基础

| 小节 | 内容 |
|---|---|
| [1.1 坐标系](./基础/坐标系.md) | ECEF、WGS-84、ENU 与载体坐标系 |
| [1.2 相机模型](./基础/相机模型.md) | 内参、外参、投影模型 |
| [1.3 卡尔曼滤波](./基础/卡尔曼滤波.md) | 预测与更新、Q/R 调参直觉 |
| [1.4 图像变换与三维重建](./基础/图像变换与三维重建.md) | 透视变换、逆透视变换 IPM、NeRF |
| [1.6 数据集](./基础/数据集.md) | Argoverse、nuScenes |
| [1.7-1.10 AI 基础](./基础/AI基础.md) | Transformer、NLP、NAS、强化学习 |

### 硬件

| 小节 | 内容 |
|---|---|
| [2.1 传感器](./硬件/传感器.md) | 摄像头、激光雷达、毫米波雷达、超声波雷达、GNSS、IMU |
| [2.2-2.3 计算与辅助单元](./硬件/计算与辅助单元.md) | 车载计算平台、V2X、黑匣子 |
| [2.4 传感器标定](./硬件/传感器标定.md) | 内参标定、外参标定、离线/在线标定 |

### 定位

| 小节 | 内容 |
|---|---|
| [3.1 SLAM 基础](./定位/SLAM基础.md) | 视觉/激光 SLAM 与经典算法 |
| [3.2 高精地图](./定位/高精地图.md) | 核心图层与制作流程 |
| [3.3 多传感器融合定位](./定位/多传感器融合定位.md) | 融合架构与传感器互补 |
| [3.4 GNSS-INS 组合导航](./定位/GNSS-INS组合导航.md) | GNSS 误差、RTK/PPP、组合导航 |

---

## 📁 目录结构

```
.
├── 基础/               # 坐标系、相机模型、卡尔曼滤波、图像变换、数据集、AI 基础
├── 硬件/               # 传感器、计算与辅助单元、传感器标定
├── 定位/               # SLAM、高精地图、多传感器融合定位、GNSS-INS 组合导航
├── imgs/               # 公共配图
└── demo/               # VitePress 交互式站点（含 Vue 交互组件）
```

> 每个章节下的 Markdown 文件都包含完整笔记正文，并在顶部附有对应在线交互演示的链接。

---

## 🎛️ 交互式演示

| 演示 | 所属章节 | 可以体验什么 |
|---|---|---|
| [坐标系变换](https://gotonote.github.io/Autopilot-Notes/基础/坐标系) | 基础 1.1 | 拖动车辆位置与航向，观察载体坐标点到世界坐标的变换 |
| [相机投影](https://gotonote.github.io/Autopilot-Notes/基础/相机模型) | 基础 1.2 | 调节焦距、相机高度、目标位置，实时看包围盒投影变化 |
| [卡尔曼滤波](https://gotonote.github.io/Autopilot-Notes/基础/卡尔曼滤波) | 基础 1.3 | 调节过程噪声 Q 与观测噪声 R，观察估计曲线与 RMSE |
| [数据集对比](https://gotonote.github.io/Autopilot-Notes/基础/数据集) | 基础 1.6 | 按任务筛选并对比 Argoverse / nuScenes 传感器配置 |
| [传感器探索](https://gotonote.github.io/Autopilot-Notes/硬件/传感器) | 硬件 2.1 | 切换晴天/雨雾/夜间/隧道，查看各传感器有效范围与表现 |
| [融合定位仿真](https://gotonote.github.io/Autopilot-Notes/定位/多传感器融合定位) | 定位 3.3 | 在 GNSS 遮挡区观察 IMU 漂移与融合定位的误差对比 |

---

## 🛠️ 本地运行交互站点

需要 Node.js 18+：

```bash
cd demo
npm install
npm run dev
```

构建静态站点：

```bash
cd demo
npm run build
npm run preview
```

推送到 `main` 且 `demo/**` 有变更时，GitHub Actions 会自动构建并部署到 GitHub Pages。

---

## 🤝 参与贡献

> **由于作者水平有限，欢迎大家积极提交改进意见**

1. **Fork** 本仓库
2. **修改/新增** 内容（请遵循[文章撰写规范](./文章撰写规范.md)）
3. **提交 PR**，描述你的修改内容
4. **等待审核** 合并

### 贡献者

感谢所有为本项目做出贡献的朋友！

<a href="https://github.com/gotonote/Autopilot-Notes/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=gotonote/Autopilot-Notes" alt="Contributors" />
</a>

---

## 📄 许可证

本项目采用 [MIT License](./LICENSE) 开源协议。

<div align="center">

**⭐ 如果本项目对你有帮助，欢迎 Star 支持！**

[<img src="https://img.shields.io/github/stars/gotonote/Autopilot-Notes?style=social" alt="Stars">](https://github.com/gotonote/Autopilot-Notes)

</div>
