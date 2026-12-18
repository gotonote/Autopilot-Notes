# 1.1 坐标系

自动驾驶的多传感器融合定位通常会同时涉及两类坐标系：

- **全局坐标系**：地理/导航坐标系（如 ECEF、WGS-84、ENU），用于表示定位结果与 GNSS/高精地图输入。
- **局部坐标系**：载体自身以及传感器各自的坐标系（相机、激光雷达、IMU 等），输入数据都在局部坐标系下。

## ECEF 地心地固坐标系

原点位于地球质心，随地球一起转动：X 轴指向本初子午线与赤道交点，Z 轴指向北极，Y 轴构成右手系。经纬高 $(\lambda,\phi,h)$ 与 ECEF 的转换：

$$
\begin{aligned}
x &= (N+h)\cos\phi\cos\lambda \\
y &= (N+h)\cos\phi\sin\lambda \\
z &= [N(1-e^2)+h]\sin\phi
\end{aligned}
$$

其中 $N=\dfrac{a}{\sqrt{1-e^2\sin^2\phi}}$ 为卯酉圈曲率半径。

## WGS-84 与 ENU

- **WGS-84**：最常用的大地基准，长半径 $a=6378137.0\text{ m}$，短半径 $b=6356752.3142\text{ m}$，扁率约 $1/298.257$。
- **ENU（东北天）**：以车辆附近某点为原点的局部切平面坐标系，便于做短期运动建模与可视化。

## 世界坐标系与载体坐标系

载体坐标系以车辆中心为原点，$x_b$ 指向车前、$y_b$ 指向左侧，车辆在世界坐标系中的位置为 $(x,y)$、航向角为 $\psi$。载体坐标系中的点 $(x_b, y_b)$ 转换到世界坐标系：

$$
\begin{bmatrix}x_w\\y_w\end{bmatrix}
=
\begin{bmatrix}x\\y\end{bmatrix}
+
\begin{bmatrix}\cos\psi & -\sin\psi\\ \sin\psi & \cos\psi\end{bmatrix}
\begin{bmatrix}x_b\\y_b\end{bmatrix}
$$

拖动下面的滑杆，观察车辆位姿和点偏移变化时，世界坐标点如何移动：

<CoordinateFrames />

## 小结

| 坐标系 | 原点 | 用途 |
|---|---|---|
| ECEF | 地心 | 全球统一的笛卡尔坐标 |
| WGS-84 (LLA) | 椭球 | GNSS 输出、地图基准 |
| ENU | 局部地面点 | 局部导航与算法建模 |
| 载体坐标系 | 车辆中心 | 传感器数据表达 |
