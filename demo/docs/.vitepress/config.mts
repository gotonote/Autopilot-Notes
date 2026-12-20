import { defineConfig } from 'vitepress'

export default defineConfig({
  lang: 'zh-CN',
  title: 'Autopilot Notes',
  description: '自动驾驶笔记 · 交互式知识库',
  base: '/Autopilot-Notes/',
  cleanUrls: true,
  markdown: {
    math: true
  },
  themeConfig: {
    nav: [
      { text: '首页', link: '/' },
      { text: '学习路线', link: '/学习路线' },
      { text: '知识地图', link: '/知识地图' },
      { text: '基础', link: '/基础/' },
      { text: 'AI与视觉基础', link: '/AI与视觉基础/' },
      { text: '硬件', link: '/硬件/' },
      { text: '定位', link: '/定位/' },
      { text: '世界模型', link: '/世界模型/' }
    ],
    sidebar: {
      '/基础/': [
        {
          text: '基础',
          items: [
            { text: '章节总览', link: '/基础/' },
            { text: '1.1 坐标系', link: '/基础/坐标系' },
            { text: '1.2 相机模型与投影', link: '/基础/相机模型' },
            { text: '1.3 卡尔曼滤波', link: '/基础/卡尔曼滤波' }
          ]
        }
      ],
      '/AI与视觉基础/': [
        {
          text: 'AI 与视觉基础',
          items: [
            { text: '章节总览', link: '/AI与视觉基础/' },
            { text: '2.1 图像变换', link: '/AI与视觉基础/图像变换' },
            { text: '2.2 三维重建', link: '/AI与视觉基础/三维重建' },
            { text: '2.3 数据集', link: '/AI与视觉基础/数据集' },
            { text: '2.4 Transformer', link: '/AI与视觉基础/Transformer' },
            { text: '2.5 NLP 与 NAS', link: '/AI与视觉基础/NLP与NAS' },
            { text: '2.6 强化学习', link: '/AI与视觉基础/强化学习' },
            { text: '2.7 视觉与多模态预训练模型', link: '/AI与视觉基础/视觉与多模态预训练模型' }
          ]
        }
      ],
      '/硬件/': [
        {
          text: '硬件',
          items: [
            { text: '章节总览', link: '/硬件/' },
            { text: '3.1 传感器', link: '/硬件/传感器' },
            { text: '3.2-3.3 计算与辅助单元', link: '/硬件/计算与辅助单元' },
            { text: '3.4 传感器标定', link: '/硬件/传感器标定' },
            { text: '3.4.1 内参标定', link: '/硬件/内参标定' },
            { text: '3.4.2 外参标定', link: '/硬件/外参标定' }
          ]
        }
      ],
      '/定位/': [
        {
          text: '定位',
          items: [
            { text: '章节总览', link: '/定位/' },
            { text: '4.1 SLAM 基础', link: '/定位/SLAM基础' },
            { text: '4.2 高精地图', link: '/定位/高精地图' },
            { text: '4.3 多传感器融合定位', link: '/定位/多传感器融合定位' },
            { text: '4.4 GNSS-INS 组合导航', link: '/定位/GNSS-INS组合导航' }
          ]
        }
      ],
      '/世界模型/': [
        {
          text: '世界模型',
          items: [
            { text: '章节总览', link: '/世界模型/' },
            { text: '5.1 JEPA 与自监督世界模型', link: '/世界模型/JEPA与世界模型' },
            { text: '5.2 扩散模型', link: '/世界模型/扩散模型' },
            { text: '5.3 VLA 与端到端自动驾驶', link: '/世界模型/VLA与端到端自动驾驶' }
          ]
        }
      ]
    },
    search: {
      provider: 'local'
    },
    socialLinks: [
      { icon: 'github', link: 'https://github.com/gotonote/Autopilot-Notes' }
    ],
    docFooter: {
      prev: '上一篇',
      next: '下一篇'
    },
    editLink: {
      pattern: 'https://github.com/gotonote/Autopilot-Notes/edit/main/demo/docs/:path',
      text: '在 GitHub 编辑此页'
    },
    footer: {
      message: '系统性学习自动驾驶技术的开源知识库',
      copyright: 'MIT License'
    }
  }
})
