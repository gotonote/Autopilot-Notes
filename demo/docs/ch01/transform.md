# 1.4 图像变换与三维重建

## 图像变换

自动驾驶中常见的图像变换包括平移、旋转、缩放、仿射变换与透视变换。其中 **逆透视变换（IPM, Inverse Perspective Mapping）** 用于把透视相机拍到的地面图像映射成俯视图（BEV），便于车道线检测和距离估计。

对于地面平面，透视投影是一个单应性（Homography）变换：

$$
s\begin{bmatrix}u\\v\\1\end{bmatrix}
=
H
\begin{bmatrix}X_w\\Y_w\\1\end{bmatrix}
$$

其中 $H = K [r_1\ r_2\ t]$，$r_1,r_2$ 为外参旋转矩阵在地面平面上的前两列。已知相机内外参即可求解 $H$，对图像做透视变换得到 BEV 图。

> 交互体验：在 [1.2 相机模型](/ch01/camera) 中拖动相机高度与焦距，可以看到透视投影中地面网格的收敛规律；IPM 本质上就是把这种收敛的网格拉正为均匀网格。

## 交互演示

拖动相机高度、俯仰角和焦距，观察左侧相机透视画面与右侧 BEV 俯视图的对应关系：

<IpmDemo />

## 三维重建

传统三维重建流程：特征提取与匹配 → 对极几何/位姿估计 → 三角化与 BA 优化 → 稠密重建与网格化。

**NeRF（Neural Radiance Fields）** 用 MLP 表示场景：

$$
F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\mathbf{c}, \sigma)
$$

沿相机射线采样点做体渲染积分得到像素颜色，通过多视角图像联合优化网络参数。NeRF 及其后续工作（Instant-NGP、3DGS）在自动驾驶仿真、新视角合成和场景重建中被广泛使用。
