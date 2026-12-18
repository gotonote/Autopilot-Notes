<div align="center">

# 🚗 自动驾驶笔记 Autopilot Notes

> **系统性学习自动驾驶技术的开源知识库** ｜ 包含基础、硬件、定位三大章节的技术笔记

<p align="center">

[![Stars](https://img.shields.io/github/stars/gotonote/Autopilot-Notes?style=flat-square&logo=github&label=Stars&color=gold)](https://github.com/gotonote/Autopilot-Notes)
[![Forks](https://img.shields.io/github/forks/gotonote/Autopilot-Notes?style=flat-square&logo=github&label=Forks&color=9cf)](https://github.com/gotonote/Autopilot-Notes/fork)
[![Contributors](https://img.shields.io/github/contributors/gotonote/Autopilot-Notes?style=flat-square&logo=github&label=Contributors&color=orange)](https://github.com/gotonote/Autopilot-Notes/graphs/contributors)
[![License](https://img.shields.io/github/license/gotonote/Autopilot-Notes?style=flat-square&label=License&color=blue)](./LICENSE)
[![最近更新](https://img.shields.io/github/last-commit/gotonote/Autopilot-Notes?style=flat-square&label=最近更新)](https://github.com/gotonote/Autopilot-Notes/commits/main)
[![PRs Welcome](https://img.shields.io/badge/PRs-Welcome-ff69b4?style=flat-square)](https://github.com/gotonote/Autopilot-Notes/pulls)

</p>

**[🚀 快速开始](#-快速开始)** · **[📊 内容概览](#-内容概览)** · **[📚 目录结构](#-目录结构)** · **[🤝 参与贡献](#-参与贡献)**

</div>

---

## 📋 仓库简介

随着各大科技公司积极布局，**自动驾驶**成为新的技术风口。本仓库旨在系统性总结和分享自动驾驶技术方案，帮助开发者从入门到进阶全面掌握相关知识。

### ✨ 特色

- 📚 **体系完整** - 涵盖自动驾驶基础理论、硬件平台与定位技术三大核心章节
- 🧭 **由浅入深** - 从坐标系、滤波等基础知识，到传感器硬件与 SLAM、高精地图、多传感器融合定位
- 🤝 **开源共建** - 欢迎提交 PR，一起完善文档

---

## 🚀 快速开始

### 推荐学习路径

```
┌─────────────────────────────────────────────────────────┐
│                    自动驾驶学习路线                      │
├─────────────────────────────────────────────────────────┤
│           阶段1：基础  →  阶段2：硬件  →  阶段3：定位    │
└─────────────────────────────────────────────────────────┘
```

---

## 📊 内容概览

### 🎯 自动驾驶分级（SAE）

| 级别 | 名称 | 描述 | 人类参与 |
|:----:|:-----|:-----|:--------:|
| L0 | 人工驾驶 | 无自动化 | 全程 |
| L1 | 辅助驾驶 | 单一功能辅助 | 主要 |
| L2 | 部分自动驾驶 | 组合功能辅助 | 监督 |
| L3 | 有条件自动驾驶 | 特定场景自动 | 待命 |
| L4 | 高度自动驾驶 | 大部分场景自动 | 可选 |
| L5 | 完全自动驾驶 | 全场景自动 | 无需 |

### 🗂️ 章节导航

| 章节 | 主题 | 核心内容 |
|:----:|:-----|:---------|
| [ch01 基础](./ch01_基础/) | 理论奠基 | 坐标系 · 参数 · 滤波 · 图像变换 · 三维重建 · 数据集 · Transformer · NLP · NAS · 强化学习 |
| [ch02 硬件](./ch02_硬件/) | 看得见 · 算得动 | 传感器 · 计算单元 · 辅助单元 · 传感器标定 |
| [ch03 定位](./ch03_定位/) | 我在哪里 | SLAM 基础 · 高精地图 · 多传感器融合定位 · GNSS-INS 组合导航 |

---

## 📚 目录结构

<details open>
<summary><b>📖 点击展开完整目录</b></summary>

### **1. [基础](./ch01_基础/)**
|---- 1.1 [坐标系](./ch01_基础/1.1%20坐标系/1.1.1%20坐标系.md)  
|---- 1.2 [参数](./ch01_基础/1.2%20参数/1.2.1%20相机模型—内参、外参.md)  
|---- 1.3 [滤波](./ch01_基础/1.3%20滤波/1.3.1%20卡尔曼滤波-KalmanFilter.md)  
|---- 1.4 [图像变换](./ch01_基础/1.4%20图像变换/)  
|---- 1.5 [三维重建](./ch01_基础/1.5%20三维重建/)  
|---- 1.6 [数据集](./ch01_基础/1.6%20数据集/)  
|---- 1.7 [Transformer](./ch01_基础/1.7%20Transformer/)  
|---- 1.8 [NLP自然语言处理](./ch01_基础/1.8%20NLP自然语言处理/)  
|---- 1.9 [神经网络结构搜索(NAS)](./ch01_基础/1.9%20神经网络结构搜索(NAS)/)  
|---- 1.10 [强化学习](./ch01_基础/1.10%20强化学习/)

### **2. [硬件](./ch02_硬件/)**
|---- 2.1 [传感器](./ch02_硬件/2.1%20传感器/)  
|---- 2.2 [计算单元](./ch02_硬件/2.2%20计算单元/)  
|---- 2.3 [辅助单元](./ch02_硬件/2.3%20辅助单元/)  
|---- 2.4 [传感器标定](./ch02_硬件/2.4%20传感器标定/)

### **3. [定位](./ch03_定位/)**
|---- 3.1 [SLAM基础](./ch03_定位/3.1%20SLAM基础.md)  
|---- 3.2 [高精地图](./ch03_定位/3.2%20高精地图.md)  
|---- 3.3 [多传感器融合定位](./ch03_定位/3.3%20多传感器融合定位.md)  
|---- 3.4 [GNSS-INS组合导航](./ch03_定位/3.4%20GNSS-INS组合导航.md)

</details>

---

## 🤝 参与贡献

> **由于作者水平有限，欢迎大家积极提交改进意见**

### 如何贡献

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
