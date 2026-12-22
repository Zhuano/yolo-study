# YOLO 基础学习笔记（YOLOv5 → YOLO11）

大二上学期（2026 秋）课余自学记录。主线参考李沐《动手学深度学习》，
结合 YOLOv5 / YOLO11 的原理与 Ultralytics 源码，边学边写了一些 demo 和注释，
记录自己的学习过程与心得。

## 学习路线

1. **卷积基础**（《动手学深度学习》）：二维互相关 → 卷积核学习 → padding / stride
2. **锚框（Anchor）教学 demo**：YOLOv5 风格的 anchor-based 检测流水线
   （特征网格 → 锚框 → 与 GT 匹配 `assign_anchor_to_gt` → 偏移与置信度回归）
3. **YOLO11 总装三讲**（自己的笔记）：
   - 第一讲 · 网络的长相：卷积堆叠、kernel / padding / stride、特征图尺寸、模块化
   - 第二讲 · Head 输出的"巨大张量"里装了什么：每个尺度输出多少数、DFL `reg_max=16`、每格点 65 个数
   - 第三讲 · 分配与损失：87360 个预测里谁学这个框 → TAL（Task-Aligned Assigner）
4. **TAL 源码精读**：Ultralytics `TaskAlignedAssigner` 摘录（对照笔记用）
5. **banana 小数据集项目**：CSV → YOLO 标签转换 + 数据集读取

## 文件

| 文件 | 说明 |
|---|---|
| `conv_kernel_learning.py` | 二维互相关 + 用梯度下降学卷积核 |
| `conv_padding_stride_demo.py` | padding / stride 对输出尺寸的影响 |
| `draw_bboxes.py` | matplotlib 画检测框的小工具 |
| `yolov5_anchor_demo.py` | 锚框教学代码（anchor-based 全流程，YOLOv5 风格） |
| `lesson1.py` | 总装课 · 第一讲：网络的长相（YOLO11 结构笔记） |
| `lesson2.py` | 总装课 · 第二讲：Head 输出张量里装了什么 |
| `lesson3.py` | 总装课 · 第三讲：标签分配与损失（TAL） |
| `tal_original.py` | Ultralytics TaskAlignedAssigner 源码摘录（对照用，非自写） |
| `banana_dataset.py` | banana 数据集读取 |
| `banana_to_yolo.py` | CSV 标签 → YOLO txt 转换 |
| `banana.yaml` / `yolo11_original.yaml` | 数据集配置 / YOLO11 官方结构 |
| `banana-detection/*/label.csv` | 原始标签 CSV 示例（图片未上传） |
| `img/` | demo 输出示例图 |

## 运行

依赖：Python 3 + PyTorch、numpy、opencv-python、matplotlib、pandas、ultralytics。
各 `.py` 顶部有详细注释，可直接 `python <file>.py` 运行单个 demo。

## 说明

- 除 `tal_original.py`（Ultralytics 源码摘录）和 `yolo11_original.yaml`（官方结构）外，
  demo 与笔记注释均为自己编写。
- banana 数据集图片、训练输出（`runs/`）和 `yolo11n.pt` 权重体积较大，未上传本仓库。
