<script setup lang="ts">
import { ref, computed } from 'vue'

type Dataset = {
  id: string
  name: string
  org: string
  color: string
  summary: string
  highlights: string[]
  sensors: { type: string; detail: string }[]
  tags: string[]
}

const datasets: Dataset[] = [
  {
    id: 'argoverse',
    name: 'Argoverse',
    org: 'Argo AI',
    color: '#38bdf8',
    summary:
      '大规模自动驾驶数据集，覆盖多个城市和天气条件，包含激光雷达、相机、GPS、IMU 等多种传感器数据，提供丰富的 3D 标注与高精地图。',
    highlights: [
      '超过 1000 小时驾驶数据',
      '覆盖城市道路、高速公路等多种场景',
      '包含车辆、行人、骑行、交通标志等 11+ 类别标注',
      '配套高精地图与轨迹预测任务'
    ],
    sensors: [
      { type: '激光雷达', detail: '32 线，用于 3D 点云与标注' },
      { type: '相机', detail: '多视角环视相机，记录纹理与语义' },
      { type: 'GPS / IMU', detail: '提供车辆位姿与运动状态' },
      { type: '高精地图', detail: '车道线、交通要素矢量地图' }
    ],
    tags: ['3D 检测', '轨迹预测', '高精地图']
  },
  {
    id: 'nuscenes',
    name: 'nuScenes',
    org: 'Motional',
    color: '#a78bfa',
    summary:
      '以多传感器配置著称的城市道路数据集，采集于波士顿与新加坡，覆盖白天、黑夜、晴天、雨天等复杂场景，广泛用于 BEV 感知与多模态融合研究。',
    highlights: [
      '1000 个片段，每个约 20 秒，总计约 242 km',
      '覆盖城市、住宅、郊区、工业区与多种天气',
      '6 相机 360° 环视 + 5 毫米波雷达 + 1 激光雷达',
      '提供 nuscenes-devkit 工具链与完整标定信息'
    ],
    sensors: [
      { type: '相机', detail: '6 台彩色相机，1600×900，12 Hz' },
      { type: '激光雷达', detail: '1 台 32 线，20 Hz，360°，70 m' },
      { type: '毫米波雷达', detail: '5 个 77 GHz 雷达，13 Hz，250 m' },
      { type: 'GPS / IMU', detail: 'RTK 20 mm，IMU 1000 Hz' }
    ],
    tags: ['BEV 感知', '多传感器融合', '3D 检测']
  }
]

const activeId = ref('argoverse')
const active = computed(() => datasets.find((d) => d.id === activeId.value)!)
const tagFilter = ref('all')

const allTags = Array.from(new Set(datasets.flatMap((d) => d.tags)))
const filtered = computed(() =>
  tagFilter.value === 'all'
    ? datasets
    : datasets.filter((d) => d.tags.includes(tagFilter.value))
)
</script>

<template>
  <div class="ds-demo">
    <div class="ds-filters">
      <button type="button" :class="{ active: tagFilter === 'all' }" @click="tagFilter = 'all'">全部</button>
      <button
        v-for="t in allTags"
        :key="t"
        type="button"
        :class="{ active: tagFilter === t }"
        @click="tagFilter = t"
      >
        {{ t }}
      </button>
    </div>

    <div class="ds-tabs">
      <button
        v-for="d in filtered"
        :key="d.id"
        type="button"
        :class="{ active: activeId === d.id }"
        :style="{ '--c': d.color }"
        @click="activeId = d.id"
      >
        {{ d.name }}
      </button>
    </div>

    <div v-if="filtered.length" class="ds-panel" :style="{ '--c': active.color }">
      <div class="ds-head">
        <div>
          <h3>{{ active.name }}</h3>
          <span>{{ active.org }}</span>
        </div>
        <div class="ds-tags">
          <span v-for="t in active.tags" :key="t">{{ t }}</span>
        </div>
      </div>
      <p class="ds-summary">{{ active.summary }}</p>

      <div class="ds-grid">
        <div class="ds-block">
          <div class="ds-block-title">数据亮点</div>
          <ul>
            <li v-for="h in active.highlights" :key="h">{{ h }}</li>
          </ul>
        </div>
        <div class="ds-block">
          <div class="ds-block-title">传感器配置</div>
          <div v-for="s in active.sensors" :key="s.type" class="ds-sensor">
            <b>{{ s.type }}</b>
            <span>{{ s.detail }}</span>
          </div>
        </div>
      </div>
    </div>
    <p v-else class="ds-empty">没有匹配的数据集</p>
  </div>
</template>

<style scoped>
.ds-demo {
  margin: 24px 0;
  padding: 16px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 16px;
  background: var(--vp-c-bg-soft);
}

.ds-filters,
.ds-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.ds-filters button {
  border: 1px dashed var(--vp-c-divider);
  background: transparent;
  border-radius: 999px;
  padding: 3px 10px;
  font-size: 12px;
  cursor: pointer;
  color: var(--vp-c-text-2);
}

.ds-filters button.active {
  color: var(--vp-c-brand-1);
  border-color: var(--vp-c-brand-1);
  border-style: solid;
}

.ds-tabs {
  margin-top: 12px;
}

.ds-tabs button {
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  border-radius: 10px;
  padding: 8px 16px;
  font-weight: 600;
  cursor: pointer;
}

.ds-tabs button.active {
  border-color: var(--c);
  color: var(--c);
  background: var(--vp-c-bg-soft);
}

.ds-panel {
  margin-top: 14px;
  border: 1px solid var(--vp-c-divider);
  border-top: 3px solid var(--c);
  border-radius: 12px;
  padding: 16px;
  background: var(--vp-c-bg);
}

.ds-head {
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}

.ds-head h3 {
  margin: 0;
  font-size: 18px;
  color: var(--c);
}

.ds-head span {
  font-size: 12px;
  color: var(--vp-c-text-2);
}

.ds-tags {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}

.ds-tags span {
  border: 1px solid var(--vp-c-divider);
  border-radius: 999px;
  padding: 2px 8px;
  font-size: 11px;
}

.ds-summary {
  margin: 10px 0 14px;
  font-size: 14px;
  line-height: 1.7;
  color: var(--vp-c-text-2);
}

.ds-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 16px;
}

.ds-block-title {
  font-size: 12px;
  font-weight: 600;
  color: var(--vp-c-text-2);
  margin-bottom: 6px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.ds-block ul {
  margin: 0;
  padding-left: 18px;
  font-size: 13px;
  line-height: 1.7;
}

.ds-sensor {
  display: grid;
  grid-template-columns: 96px 1fr;
  gap: 8px;
  font-size: 13px;
  padding: 5px 0;
  border-bottom: 1px dashed var(--vp-c-divider);
}

.ds-sensor b {
  color: var(--c);
}

.ds-sensor span {
  color: var(--vp-c-text-2);
}

.ds-empty {
  margin-top: 14px;
  color: var(--vp-c-text-2);
}

@media (max-width: 640px) {
  .ds-demo { padding: 10px; }
  .ds-sensor { grid-template-columns: 78px 1fr; }
}
</style>
