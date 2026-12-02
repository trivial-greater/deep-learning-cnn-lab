# Deep Learning & CNN Lab：深度学习核心笔记与纯 NumPy 动手实验

系统梳理深度学习工程策略与卷积神经网络（CNN）核心原理，并配套一个**纯 NumPy 从零实现**的可运行实验项目（含前向/反向传播、梯度检查、ResNet vs 普通深网梯度实验、Inception `1×1` 瓶颈算力对比、边缘检测与池化可视化），以及标准的 PyTorch 对照代码。

---

## 目录导航

### 一、系统学习笔记（`docs/`）
1. **[深度学习三大工程策略与《苦涩的教训》](./docs/01-dl-strategies-and-bitter-lesson.md)**
   - 迁移学习（含自然图像 → 放射影像等大域差异场景）
   - 多任务学习（硬/软参数共享、MMoE/PLE、跷跷板效应与 Loss 平衡）
   - 端到端学习（全程可微、对齐 Loss、分阶段预训练与辅助监督）
   - Rich Sutton《苦涩的教训（The Bitter Lesson）》精读与原文链接
2. **[卷积神经网络（CNN）底层原理全解析](./docs/02-cnn-fundamentals.md)**
   - 从手工边缘检测（Sobel）到可学习卷积核
   - 数学卷积 vs 互相关（交叉相关）
   - RGB 三维卷积铁律、`Filter` 与 `Kernel` 区别
   - 三大积木层（`CONV` / `POOL` / `FC`）与 `84 → 10` Softmax 输出层真相
   - LeNet-5 逐层形状/参数量核算（含经典课件勘误）
   - 参数共享与稀疏连接、感受野与 ViT、池化丢信息与跨步卷积/U-Net、深层通道数激增的原因
3. **[经典架构演进与张量维度对齐指南](./docs/03-classic-architectures.md)**
   - **VGG-16**：`3×3 same` 保长宽 + `MaxPool` 减半 + 通道翻倍
   - **ResNet**：深层网络退化痛点、残差块 `y = ReLU(F(x) + x)`、`+1` 梯度高速公路与可导性推导
   - **`1×1` 卷积**：多通道逐点融合、通道瘦身、ResNet 维度对齐
   - **Inception（GoogLeNet）**：多尺度四路并行、`1×1` 瓶颈降 90% 算力、通道配比与辅助分类器
   - **实战张量维度对齐速查表**：`Concat` vs `Add`、`Padding` / `Stride` / `1×1 Conv` / `Flatten`
4. **[目标检测（卷积滑窗 / YOLO / R-CNN）与语义分割（转置卷积 / U-Net）](./docs/04-object-detection-and-unet.md)**
   - **卷积实现滑动窗口**：FC 卷积化、`14×14 / 16×16 / 28×28` 维度演变（含 PPT 勘误）、算力减少 11.1× 的代码实现真相
   - **YOLO 全解**：网格归属与越界坐标、人工 `.txt` → 网格张量自动转换、切片保维 `0:1` 与广播掩码、IoU / NMS、Anchor Box 一格多目标
   - **转置卷积与 U-Net**：一对多盖印章与 $C^\top$、双线性插值特例证明、棋盘效应、U-Net 通道拼接融合 What + Where、与 ResNet 的历史与现代合体
5. **[人脸识别、神经风格迁移、1D/3D 卷积与经典机器学习延伸](./docs/05-face-recognition-style-transfer-and-ml-foundations.md)**
   - **人脸识别**：One-Shot 差异函数、孪生网络、Triplet Loss（`max(z, 0)` 与 ReLU/Hinge Loss 同源）、二分类 DeepFace、共享权重反向传播梯度累加、工业级 `precompute` + 向量检索全流程
   - **神经风格迁移**：CNN 逐层可视化、Gram 风格矩阵手算推导与 `A @ A.T` 实现
   - **1D / 3D 卷积推广**与 **经典 ML 理论延伸**：GMM、SVM、Cover 定理、机器学习“XX 机”图鉴与 ELM 原理

### 二、可运行动手实验项目（`numpy_cnn_lab/` + `experiments/`）
- `numpy_cnn_lab/layers.py`：纯 NumPy 实现 `Conv2D`（支持交叉相关与 180° 翻转数学卷积对照）、`MaxPool2D`、`ReLU`、`Flatten`、`Linear`、`SoftmaxCrossEntropy`（均含解析反向传播）
- `numpy_cnn_lab/blocks.py`：手写 `ResidualBlock`（含 `1×1` 维度对齐捷径）与 `InceptionModule`（四支路并行 + `np.concatenate` + 精确 MACs 算力统计）
- `numpy_cnn_lab/models.py`：`LeNet5Like`、`MiniVGG`、`DeepPlainNet`、`DeepResNet`、`MiniGoogLeNet`（含辅助分类旁枝）
- `pytorch_reference/architectures.py`：同构 PyTorch 标准参考实现
- `tests/test_all.py`：完整单元测试（含数值梯度检验、维度对齐断言、零权重恒等映射验证、Inception 算力缩减验证）

---

## 快速开始

### 1. 环境要求
仅需 Python 3.9+ 与基础科学计算库（无需 GPU，无需下载外部数据集）：

```bash
pip install -r requirements.txt
```

### 2. 运行全部单元测试（含数值梯度校验）
```bash
python -m unittest discover -s tests -v
```

### 3. 运行 4 个核心交互实验
```bash
# 实验 1：手写数字 7 的 Sobel 边缘检测、互相关 vs 数学卷积、MaxPool 效果可视化
python experiments/01_edge_and_conv_demo.py

# 实验 2：LeNet-5 / Mini-VGG / ResNet / Inception 逐层形状与真实参数量体检
python experiments/02_shape_and_param_audit.py

# 实验 3：核心对比实验 —— 普通深层 CNN vs ResNet 的底层梯度衰减与训练收敛对比
python experiments/03_resnet_vs_plain_gradient.py

# 实验 4：Inception 原始四路 vs 加入 1×1 瓶颈层的精确算力（MACs）与参数量对比
python experiments/04_inception_bottleneck_bench.py
```

运行实验后，生成的可视化结果保存在 `assets/` 目录中：
- `assets/01_edge_and_pool.png`
- `assets/02_resnet_vs_plain.png`
- `assets/03_inception_bottleneck.png`

---

## 实验结果可视化

### 1. 边缘检测、互相关 vs 数学卷积、以及 `2×2` 最大池化
![Edge Filters and MaxPool](./assets/01_edge_and_pool.png)

### 2. 浅层（5 层）vs 深层（17 层）普通 CNN 与 ResNet 对比
- **浅层 5 层**：普通 CNN（`100.0%`）与 ResNet（`100.0%`）均可正常收敛；
- **深层 17 层**：普通 CNN 退化至 **`41.7%`**（Loss `0.9612`），而 ResNet 稳定收敛至 **`100.0%`**（Loss `0.0001`）；
- **首层梯度监测（25 层）**：普通 CNN 首层梯度衰减至 `1.21e-6`，ResNet 依靠 `+ 1` 通路保持在 `3.61e-1`（高出约 **30 万倍**）。

![ResNet vs Plain CNN](./assets/02_resnet_vs_plain.png)

### 3. Inception 原始四路 vs `1×1` 瓶颈层算力对比（`28×28×192` 输入）
- `5×5` 支路计算量从 **1.20 亿 MACs** 降至 **1,244 万 MACs**（下降 **89.7%**）；
- 模块总计算量下降 **57.8%**，总参数量下降 **57.7%**，且用 `1×1` 将 `MaxPool` 支路从 `192` 通道压缩为 `32` 通道，避免输出膨胀到 `416` 通道。

![Inception 1x1 Bottleneck Benchmark](./assets/03_inception_bottleneck.png)
