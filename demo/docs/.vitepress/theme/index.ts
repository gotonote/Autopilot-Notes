import DefaultTheme from 'vitepress/theme'
import CameraProjection from './components/CameraProjection.vue'
import CoordinateFrames from './components/CoordinateFrames.vue'
import KalmanFilter from './components/KalmanFilter.vue'
import SensorExplorer from './components/SensorExplorer.vue'
import DatasetExplorer from './components/DatasetExplorer.vue'
import FusionLocalization from './components/FusionLocalization.vue'
import ChapterShowcase from './components/ChapterShowcase.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('CameraProjection', CameraProjection)
    app.component('CoordinateFrames', CoordinateFrames)
    app.component('KalmanFilter', KalmanFilter)
    app.component('SensorExplorer', SensorExplorer)
    app.component('DatasetExplorer', DatasetExplorer)
    app.component('FusionLocalization', FusionLocalization)
    app.component('ChapterShowcase', ChapterShowcase)
  }
}
