import DefaultTheme from 'vitepress/theme'
import CameraProjection from './components/CameraProjection.vue'
import CoordinateFrames from './components/CoordinateFrames.vue'
import KalmanFilter from './components/KalmanFilter.vue'
import SensorExplorer from './components/SensorExplorer.vue'
import DatasetExplorer from './components/DatasetExplorer.vue'
import FusionLocalization from './components/FusionLocalization.vue'
import ChapterShowcase from './components/ChapterShowcase.vue'
import IpmDemo from './components/IpmDemo.vue'
import AttentionDemo from './components/AttentionDemo.vue'
import RlDemo from './components/RlDemo.vue'
import DistortionDemo from './components/DistortionDemo.vue'
import SlamLoopDemo from './components/SlamLoopDemo.vue'
import HdmapDemo from './components/HdmapDemo.vue'
import GnssSkyDemo from './components/GnssSkyDemo.vue'
import ComputeBudget from './components/ComputeBudget.vue'
import DiffusionDemo from './components/DiffusionDemo.vue'
import VlaDemo from './components/VlaDemo.vue'
import VisionEncoderDemo from './components/VisionEncoderDemo.vue'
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
    app.component('IpmDemo', IpmDemo)
    app.component('AttentionDemo', AttentionDemo)
    app.component('RlDemo', RlDemo)
    app.component('DistortionDemo', DistortionDemo)
    app.component('SlamLoopDemo', SlamLoopDemo)
    app.component('HdmapDemo', HdmapDemo)
    app.component('GnssSkyDemo', GnssSkyDemo)
    app.component('ComputeBudget', ComputeBudget)
    app.component('DiffusionDemo', DiffusionDemo)
    app.component('VlaDemo', VlaDemo)
    app.component('VisionEncoderDemo', VisionEncoderDemo)
  }
}
