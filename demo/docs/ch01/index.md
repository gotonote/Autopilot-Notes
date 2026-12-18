# ch01 基础

基础章节为后续的硬件与定位内容打底：先建立坐标与相机模型的空间直觉，再理解滤波、图像变换、数据集和 AI 基础组件。

<div class="card-grid">
  <a class="card" href="./coordinates">
    <h3>1.1 坐标系</h3>
    <p>ECEF、WGS-84、ENU 与载体坐标系之间的转换关系</p>
  </a>
  <a class="card" href="./camera">
    <h3>1.2 相机模型与投影</h3>
    <p>拖动焦距、相机高度与目标位置，实时观察成像变化</p>
  </a>
  <a class="card" href="./kalman">
    <h3>1.3 卡尔曼滤波</h3>
    <p>观测噪声与过程噪声如何影响状态估计</p>
  </a>
  <a class="card" href="./transform">
    <h3>1.4 图像变换与三维重建</h3>
    <p>透视变换、逆透视变换 IPM 与 NeRF 概览</p>
  </a>
  <a class="card" href="./datasets">
    <h3>1.6 数据集</h3>
    <p>Argoverse 与 nuScenes 的传感器配置与适用任务</p>
  </a>
  <a class="card" href="./ai">
    <h3>1.7-1.10 AI 基础</h3>
    <p>Transformer、NLP、神经网络结构搜索与强化学习</p>
  </a>
</div>

## 学习建议

1. **先看图再推公式**：坐标系和相机模型先通过交互 demo 建立直觉，再回头看公式。
2. **理解噪声与不确定性**：卡尔曼滤波是贯穿定位章节的核心工具，建议拖动 Q、R 观察曲线变化。
3. **数据与模型并重**：了解数据集能帮你快速搞清楚“输入长什么样”。
