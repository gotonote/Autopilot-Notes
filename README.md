<div align="center">

# 🚗 自动驾驶笔记 Autopilot Notes

> **系统性学习自动驾驶技术的开源知识库** ｜ 基础、AI与视觉基础、硬件、定位、世界模型五大章节，内置可交互演示

<p align="center">

[![Stars](https://img.shields.io/github/stars/gotonote/Autopilot-Notes?style=flat-square&logo=github&label=Stars&color=gold)](https://github.com/gotonote/Autopilot-Notes)
[![Forks](https://img.shields.io/github/forks/gotonote/Autopilot-Notes?style=flat-square&logo=github&label=Forks&color=9cf)](https://github.com/gotonote/Autopilot-Notes/fork)
[![Contributors](https://img.shields.io/github/contributors/gotonote/Autopilot-Notes?style=flat-square&logo=github&label=Contributors&color=orange)](https://github.com/gotonote/Autopilot-Notes/graphs/contributors)
[![License](https://img.shields.io/github/license/gotonote/Autopilot-Notes?style=flat-square&label=License&color=blue)](./LICENSE)
[![最近更新](https://img.shields.io/github/last-commit/gotonote/Autopilot-Notes?style=flat-square&label=最近更新)](https://github.com/gotonote/Autopilot-Notes/commits/main)

</p>

**[🌐 在线阅读](https://gotonote.github.io/Autopilot-Notes/)** · **[🗺️ 学习路线](https://gotonote.github.io/Autopilot-Notes/学习路线)** · **[🧭 知识地图](https://gotonote.github.io/Autopilot-Notes/知识地图)** · **[📖 基础](#-基础)** · **[🎨 AI 与视觉基础](#-ai-与视觉基础)** · **[📡 硬件](#-硬件)** · **[🛰️ 定位](#-定位)** · **[🧠 世界模型](#-世界模型)** · **[🛠️ 本地运行](#-本地运行交互站点)**

</div>

---

## 📋 仓库简介

随着各大科技公司积极布局，**自动驾驶**成为新的技术风口。本仓库旨在系统性总结和分享自动驾驶技术方案，帮助开发者从入门到进阶全面掌握相关知识。

本仓库由 **5 个章节、22 篇笔记**组成，每篇笔记按「导读 → 本节要点 → 交互演示 → 详细内容」组织，并配齐公式、表格与 SVG 示意图。

除了 Markdown 笔记，仓库还在 [`demo/`](./demo/) 中提供了基于 **VitePress** 的交互式文档站点，内置 **17 个可交互演示**：坐标系变换、相机投影、卡尔曼滤波、逆透视变换 IPM、数据集对比、自注意力、Q-learning、视觉编码器、传感器覆盖范围、算力预算、相机畸变、SLAM 回环、高精地图图层、融合定位仿真、GNSS 卫星可见性、扩散加噪/去噪过程、VLA 视觉-语言-动作流程。

---

## 🗺️ 学习路线

推荐按 **基础 → AI 与视觉基础 → 硬件 → 定位 → 世界模型** 的顺序学习：

1. **基础**：坐标系 → 相机模型与投影 → 卡尔曼滤波
2. **AI 与视觉基础**：图像变换 → 三维重建 → 数据集 → Transformer → NLP 与 NAS → 强化学习 → 视觉与多模态预训练
3. **硬件**：传感器 → 计算与辅助单元 → 传感器标定（内参标定 / 外参标定）
4. **定位**：SLAM 基础 → 高精地图 → 多传感器融合定位 → GNSS-INS 组合导航
5. **世界模型**：JEPA 与自监督世界模型 → 扩散模型 → VLA 与端到端自动驾驶（后续将补充扩散策略、驾驶世界模型等）

完整学习路线、前置知识关系与自查清单见 [学习路线页面](https://gotonote.github.io/Autopilot-Notes/学习路线)。

---

## 🧭 章节导航

### 基础

| 小节 | 内容 |
|---|---|
| [1.1 坐标系](./基础/坐标系.md) | ECEF、WGS-84、ENU 与载体坐标系 |
| [1.2 相机模型与投影](./基础/相机模型.md) | 内参、外参、投影模型 |
| [1.3 卡尔曼滤波](./基础/卡尔曼滤波.md) | 预测与更新、Q/R 调参直觉 |

### AI 与视觉基础

| 小节 | 内容 |
|---|---|
| [2.1 图像变换](./AI与视觉基础/图像变换.md) | 刚体/相似/仿射/透视变换、逆透视变换 IPM |
| [2.2 三维重建](./AI与视觉基础/三维重建.md) | 三维重建流程、神经场表示、NeRF |
| [2.3 数据集](./AI与视觉基础/数据集.md) | Argoverse、nuScenes |
| [2.4 Transformer](./AI与视觉基础/Transformer.md) | 自注意力、多头注意力、位置编码 |
| [2.5 NLP 与 NAS](./AI与视觉基础/NLP与NAS.md) | BERT、语言模型、神经网络结构搜索 |
| [2.6 强化学习](./AI与视觉基础/强化学习.md) | MDP、价值方法、策略梯度与 Q-learning |
| [2.7 视觉与多模态预训练模型](./AI与视觉基础/视觉与多模态预训练模型.md) | ViT、CLIP、SigLIP、DINOv2 的架构、训练信号与对比 |

### 硬件

| 小节 | 内容 |
|---|---|
| [3.1 传感器](./硬件/传感器.md) | 摄像头、激光雷达、毫米波雷达、超声波雷达、GNSS、IMU |
| [3.2-3.3 计算与辅助单元](./硬件/计算与辅助单元.md) | 车载计算平台、V2X、黑匣子 |
| [3.4 传感器标定](./硬件/传感器标定.md) | 标定总览：内参与外参标定的区别与联系 |
| [3.4.1 内参标定](./硬件/内参标定.md) | 相机焦距、主点、畸变与张正友棋盘格标定法 |
| [3.4.2 外参标定](./硬件/外参标定.md) | 传感器与车身 / 多传感器外参、离线与在线标定 |

### 定位

| 小节 | 内容 |
|---|---|
| [4.1 SLAM 基础](./定位/SLAM基础.md) | 视觉/激光 SLAM 与经典算法 |
| [4.2 高精地图](./定位/高精地图.md) | 核心图层与制作流程 |
| [4.3 多传感器融合定位](./定位/多传感器融合定位.md) | 融合架构与传感器互补 |
| [4.4 GNSS-INS 组合导航](./定位/GNSS-INS组合导航.md) | GNSS 误差、RTK/PPP、组合导航 |

### 世界模型

| 小节 | 内容 |
|---|---|
| [5.1 JEPA 与自监督世界模型](./世界模型/JEPA与世界模型.md) | JEPA 架构、训练目标、I-JEPA / V-JEPA / V-JEPA 2 与自动驾驶应用 |
| [5.2 扩散模型](./世界模型/扩散模型.md) | 前向/反向过程、DDPM/DDIM、CFG、Latent Diffusion、DiT 与自动驾驶应用 |
| [5.3 VLA 与端到端自动驾驶](./世界模型/VLA与端到端自动驾驶.md) | VLA 架构、动作头、训练阶段、与传统模块化对比及自动驾驶应用 |

---

## 📁 目录结构

```
.
├── 基础/               # 坐标系、相机模型与投影、卡尔曼滤波
├── AI与视觉基础/       # 图像变换、三维重建、数据集、Transformer、NLP/NAS、强化学习、视觉预训练
├── 硬件/               # 传感器、计算与辅助单元、传感器标定
├── 定位/               # SLAM、高精地图、多传感器融合定位、GNSS-INS 组合导航
├── 世界模型/           # JEPA、扩散模型、VLA（后续扩展扩散策略 / 驾驶世界模型）
├── imgs/               # 公共配图
└── demo/               # VitePress 交互式站点（含 Vue 交互组件）
```

> 每个章节下的 Markdown 文件都包含完整笔记正文，并在顶部附有对应在线交互演示的链接。

---

## 🎛️ 交互式演示

| 章节 | 页面 | 交互演示 | 在线体验 |
|---|---|---|---|
| 基础 | 1.1 坐标系 | 载体/世界坐标系变换 | [打开](https://gotonote.github.io/Autopilot-Notes/基础/坐标系) |
| 基础 | 1.2 相机模型与投影 | 针孔相机投影 | [打开](https://gotonote.github.io/Autopilot-Notes/基础/相机模型) |
| 基础 | 1.3 卡尔曼滤波 | 过程噪声 Q / 观测噪声 R 调参 | [打开](https://gotonote.github.io/Autopilot-Notes/基础/卡尔曼滤波) |
| AI 与视觉基础 | 2.1 图像变换 | 逆透视变换 IPM 透视对比 | [打开](https://gotonote.github.io/Autopilot-Notes/AI与视觉基础/图像变换) |
| AI 与视觉基础 | 2.3 数据集 | Argoverse / nuScenes 筛选对比 | [打开](https://gotonote.github.io/Autopilot-Notes/AI与视觉基础/数据集) |
| AI 与视觉基础 | 2.4 Transformer | 自注意力权重 | [打开](https://gotonote.github.io/Autopilot-Notes/AI与视觉基础/Transformer) |
| AI 与视觉基础 | 2.6 强化学习 | Q-learning 网格世界 | [打开](https://gotonote.github.io/Autopilot-Notes/AI与视觉基础/强化学习) |
| AI 与视觉基础 | 2.7 视觉与多模态预训练模型 | 视觉编码器 patch 化与模型对比 | [打开](https://gotonote.github.io/Autopilot-Notes/AI与视觉基础/视觉与多模态预训练模型) |
| 硬件 | 3.1 传感器 | 晴天/雨雾/夜间/隧道覆盖范围对比 | [打开](https://gotonote.github.io/Autopilot-Notes/硬件/传感器) |
| 硬件 | 3.2-3.3 计算与辅助单元 | 帧率与模块耗时算力预算 | [打开](https://gotonote.github.io/Autopilot-Notes/硬件/计算与辅助单元) |
| 硬件 | 3.4.1 内参标定 | 相机径向畸变（桶形/枕形） | [打开](https://gotonote.github.io/Autopilot-Notes/硬件/内参标定) |
| 定位 | 4.1 SLAM 基础 | 里程计漂移与回环校正 | [打开](https://gotonote.github.io/Autopilot-Notes/定位/SLAM基础) |
| 定位 | 4.2 高精地图 | 高精地图图层开关 | [打开](https://gotonote.github.io/Autopilot-Notes/定位/高精地图) |
| 定位 | 4.3 多传感器融合定位 | GNSS 遮挡下 GNSS/IMU/融合 RMSE 对比 | [打开](https://gotonote.github.io/Autopilot-Notes/定位/多传感器融合定位) |
| 定位 | 4.4 GNSS-INS 组合导航 | 卫星仰角截止与 HDOP | [打开](https://gotonote.github.io/Autopilot-Notes/定位/GNSS-INS组合导航) |
| 世界模型 | 5.2 扩散模型 | 前向加噪与反向去噪过程 | [打开](https://gotonote.github.io/Autopilot-Notes/世界模型/扩散模型) |
| 世界模型 | 5.3 VLA 与端到端自动驾驶 | 视觉+语言→动作块流程 | [打开](https://gotonote.github.io/Autopilot-Notes/世界模型/VLA与端到端自动驾驶) |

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

推送到 `main` 且站点、章节内容或配图有变更时，GitHub Actions 会自动构建并部署到 GitHub Pages。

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
