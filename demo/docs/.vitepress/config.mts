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
      { text: '基础', link: '/ch01/' },
      { text: '硬件', link: '/ch02/' },
      { text: '定位', link: '/ch03/' }
    ],
    sidebar: {
      '/ch01/': [
        {
          text: 'ch01 基础',
          items: [
            { text: '章节总览', link: '/ch01/' },
            { text: '1.1 坐标系', link: '/ch01/coordinates' },
            { text: '1.2 相机模型与投影', link: '/ch01/camera' },
            { text: '1.3 卡尔曼滤波', link: '/ch01/kalman' },
            { text: '1.4 图像变换与三维重建', link: '/ch01/transform' },
            { text: '1.6 数据集', link: '/ch01/datasets' },
            { text: '1.7-1.10 AI 基础', link: '/ch01/ai' }
          ]
        }
      ],
      '/ch02/': [
        {
          text: 'ch02 硬件',
          items: [
            { text: '章节总览', link: '/ch02/' },
            { text: '2.1 传感器', link: '/ch02/sensors' },
            { text: '2.2-2.3 计算与辅助单元', link: '/ch02/compute' },
            { text: '2.4 传感器标定', link: '/ch02/calibration' }
          ]
        }
      ],
      '/ch03/': [
        {
          text: 'ch03 定位',
          items: [
            { text: '章节总览', link: '/ch03/' },
            { text: '3.1 SLAM 基础', link: '/ch03/slam' },
            { text: '3.2 高精地图', link: '/ch03/hdmap' },
            { text: '3.3 多传感器融合定位', link: '/ch03/fusion' },
            { text: '3.4 GNSS-INS 组合导航', link: '/ch03/gnss-ins' }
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
    footer: {
      message: '交互式内容 Demo',
      copyright: 'MIT License'
    }
  }
})
