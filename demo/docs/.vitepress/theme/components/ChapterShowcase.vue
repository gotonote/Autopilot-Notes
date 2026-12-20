<script setup lang="ts">
import { withBase } from 'vitepress'

const chapters = [
  {
    href: '/基础/',
    no: '01',
    title: '基础',
    desc: '坐标系、相机模型与投影、卡尔曼滤波：空间与状态估计的数学基础',
    accent: '#38bdf8',
    demos: ['坐标系变换', '相机投影', '卡尔曼滤波']
  },
  {
    href: '/AI与视觉基础/',
    no: '02',
    title: 'AI 与视觉基础',
    desc: '图像变换、三维重建、数据集、Transformer、NLP/NAS、强化学习与视觉预训练',
    accent: '#22d3ee',
    demos: ['IPM 透视', '数据集对比', '自注意力', 'Q-learning', '视觉编码器']
  },
  {
    href: '/硬件/',
    no: '03',
    title: '硬件',
    desc: '传感器、计算与辅助单元、传感器标定',
    accent: '#34d399',
    demos: ['传感器探索', '算力预算', '相机畸变']
  },
  {
    href: '/定位/',
    no: '04',
    title: '定位',
    desc: 'SLAM、高精地图、多传感器融合定位与 GNSS-INS 组合导航',
    accent: '#a78bfa',
    demos: ['SLAM 回环', '高精地图图层', '融合定位', 'GNSS 卫星']
  },
  {
    href: '/世界模型/',
    no: '05',
    title: '世界模型',
    desc: 'JEPA 自监督世界模型、扩散模型、VLA 与端到端自动驾驶',
    accent: '#f472b6',
    demos: ['JEPA 架构', '扩散去噪', 'VLA 端到端']
  }
]
</script>

<template>
  <section class="cs">
    <div class="cs-title">
      <h2>🎛️ 章节入口</h2>
      <p>点击进入章节，每个章节都内置了可拖动的交互演示</p>
    </div>
    <div class="cs-grid">
      <a v-for="c in chapters" :key="c.no" class="cs-card" :href="withBase(c.href)" :style="{ '--c': c.accent }">
        <div class="cs-no">{{ c.no }}</div>
        <h3>{{ c.title }}</h3>
        <p>{{ c.desc }}</p>
        <div class="cs-demos">
          <span v-for="d in c.demos" :key="d">{{ d }}</span>
        </div>
        <div class="cs-link">进入章节 →</div>
      </a>
    </div>
  </section>
</template>

<style scoped>
.cs {
  max-width: 1152px;
  margin: 0 auto;
  padding: 32px 24px 64px;
}
.cs-title h2 { font-size: 24px; margin-bottom: 4px; }
.cs-title p { color: var(--vp-c-text-2); margin-bottom: 24px; }
.cs-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 18px;
}
.cs-card {
  display: block;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  padding: 20px;
  background: var(--vp-c-bg-soft);
  transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
  text-decoration: none !important;
  color: inherit !important;
}
.cs-card:hover {
  transform: translateY(-6px);
  border-color: var(--c);
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.18);
}
.cs-no { font-size: 12px; font-weight: 700; letter-spacing: 0.1em; color: var(--c); }
.cs-card h3 { font-size: 22px; margin: 4px 0 8px; border-top: none !important; padding-top: 0 !important; }
.cs-card p { font-size: 14px; color: var(--vp-c-text-2); line-height: 1.6; min-height: 44px; }
.cs-demos { display: flex; flex-wrap: wrap; gap: 6px; margin: 14px 0; }
.cs-demos span {
  font-size: 11px;
  border: 1px solid var(--c);
  color: var(--c);
  border-radius: 999px;
  padding: 2px 8px;
}
.cs-link { font-size: 13px; color: var(--c); font-weight: 600; }
@media (max-width: 640px) {
  .cs { padding: 16px 16px 40px; }
}
</style>
