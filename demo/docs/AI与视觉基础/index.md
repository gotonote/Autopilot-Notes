# AI 与视觉基础

本章聚焦视觉几何、数据与深度学习基础：从图像变换和三维重建，到 Transformer、NLP、强化学习与视觉预训练模型，为感知、世界模型与 VLA 提供通用工具。

<div class="card-grid">
  <a class="card" href="./图像变换">
    <h3>2.1 图像变换</h3>
    <p>刚体/相似/仿射/透视变换与逆透视变换 IPM</p>
  </a>
  <a class="card" href="./三维重建">
    <h3>2.2 三维重建</h3>
    <p>三维重建流程、神经场表示与 NeRF 体渲染</p>
  </a>
  <a class="card" href="./数据集">
    <h3>2.3 数据集</h3>
    <p>Argoverse 与 nuScenes 的传感器配置和适用任务</p>
  </a>
  <a class="card" href="./Transformer">
    <h3>2.4 Transformer</h3>
    <p>自注意力、多头注意力、位置编码与编解码结构</p>
  </a>
  <a class="card" href="./NLP与NAS">
    <h3>2.5 NLP 与 NAS</h3>
    <p>BERT、语言模型基础与神经网络结构搜索</p>
  </a>
  <a class="card" href="./强化学习">
    <h3>2.6 强化学习</h3>
    <p>马尔可夫决策过程、价值方法、策略梯度与 Q-learning</p>
  </a>
  <a class="card" href="./视觉与多模态预训练模型">
    <h3>2.7 视觉与多模态预训练模型</h3>
    <p>ViT、CLIP、SigLIP、DINOv2：视觉骨干、图文对齐与自监督预训练</p>
  </a>
</div>

## 学习路径

1. **视觉与几何**：[2.1 图像变换](./图像变换) → [2.2 三维重建](./三维重建) → [2.3 数据集](./数据集)
2. **深度模型基础**：[2.4 Transformer](./Transformer) → [2.5 NLP 与 NAS](./NLP与NAS) → [2.6 强化学习](./强化学习)
3. **视觉表征预训练**：[2.7 视觉与多模态预训练模型](./视觉与多模态预训练模型)

## 核心内容速查

| 主题 | 关键点 |
|---|---|
| 图像变换 | 刚体/相似/仿射/透视变换；IPM 将透视图像拉正为 BEV |
| 三维重建 | 多视图重建、NeRF 神经辐射场与体渲染 |
| 数据集 | Argoverse、nuScenes 传感器配置、标注与使用 |
| Transformer | 自注意力 $\text{softmax}(QK^T/\sqrt{d_k})V$、多头与位置编码 |
| NLP / NAS | BERT 预训练任务与网络结构自动搜索 |
| 强化学习 | 值函数、策略梯度、Actor-Critic 与 Q-learning |
| 视觉预训练 | ViT 骨干、CLIP/SigLIP 图文对齐、DINOv2 自监督特征 |

> 💡 建议先完成 [基础](/基础/) 的坐标系与相机模型，再进入本章；本章与 [世界模型](/世界模型/) 中的 JEPA、扩散模型、VLA 紧密相关。

## 下一步

- 进入 [硬件](/硬件/)：了解传感器、计算单元与标定。
- 进入 [世界模型](/世界模型/)：了解 JEPA、扩散模型与 VLA。
- 查看完整 [学习路线](/学习路线)。
