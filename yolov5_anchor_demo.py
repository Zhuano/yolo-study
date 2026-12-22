"""
锚框(Anchor)教学代码 —— Anchor-Based 检测流水线（YOLOv5 风格）
重要认知(学完本文件后建立):
  · 本文件是 YOLOv5 时代的锚框范式——它教的是"问题的源头", 不是最新答案。
  · YOLOv8 及之后是 Anchor-Free: "预定义宽高"被删掉了, 但
    "每个网格点预测一个框 + 分配 + 偏移修正"的机制完整保留
    (锚框退化成锚点), 所以本文件约 80% 的机制在 v11 里依然成立。
  · YOLOv8之后版本 的 TAL 动态分配器, 是在 ① 的"静态 IoU 分配"基础上
    发展的——你会在 YOLO 原理课里遇见它, 届时回看本文件。
  · 锚框的"具体形状数值"属于版本特定层, 会作废; 本文件教的
    "机制"属于版本无关层, 不会作废。
"""

import torch
import matplotlib.pyplot as plt

torch.set_printoptions(precision=2)

# ====================== 1. 框格式工具 ======================
def box_corner_to_center(boxes):
    """角点(x1,y1,x2,y2) → 中心(cx,cy,w,h), boxes: [N,4]"""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = x2 - x1
    h = y2 - y1
    return torch.stack([cx, cy, w, h], dim=-1)

def box_center_to_corner(boxes):
    """中心(cx,cy,w,h) → 角点(x1,y1,x2,y2), boxes: [N,4]"""
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return torch.stack([x1, y1, x2, y2], dim=-1)
'''这就是在之前的draw_bboxes.py文件里面定义过的坐标标准转换工具函数'''

# ====================== 2. IoU ======================
def box_iou(boxes1, boxes2):
    """
    计算两组框两两之间的IoU(交并比)
    boxes1是预测框集合，张量形状是[预测框数量N, 4]
    boxes2是真实框集合，张量形状是[真实框数量=目标物体数量M, 4]
    IoU = 交集面积 / 并集面积, 范围[0,1], 是判断"两个框多像"的标尺
    因此一共要进行N * M次比较，最终返回的是[N, M]IoU矩阵
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    '''
    计算各自的面积，传入参数的角标和内容是0123和x1y1x2y2
    area1存储的就是所有预测框的(x2 - x1)*(y2 - y1)，area2就是真实框的相应数值
    '''
    inter_lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    inter_rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    '''
    计算两个框的交集，由于坐标原点位于左上角，因此
    交集的左上角一定是两个框各自左上角的“最大值”（靠右下的那个）
    交集的右下角一定是两个框各自右下角的“最小值”（靠左上的那个）
    在NumPy里 np.newaxis 的定义就是 None（源码里 newaxis = None）
    它的作用是“强行插入一个长度为 1 的新维度
    当使用 None 在预测集和真实集张量的不同位置插入长度为 1 的新维度时，这两个三维张量无法直接进行 Max 或 Min 运算，因为张量运算要求对应维度必须对齐
    此时，PyTorch 会启动广播机制（Broadcasting），将维度大小为 1 的一方在逻辑上复制，以同步至与另一方相同的维度大小。
    具体而言，预测集的所有框被逻辑复制了 M 次，分别负责与真实级的 M 个框一一比对
    同时，真实级的所有框被逻辑复制了 N 次，负责与预测级的 N 个框一一比对
    通过这种广播机制，代码巧妙地以向量化运算代替了低效的双层 for 循环遍历，从而一次性完成了所有框对之间的交集计算
    最终所得的是一个三维张量[N, M, 2]可以理解为一个N*M阶矩阵的每一个元素都是预测集和真实集相应框的比对后保留的max/min的x和y值
    '''
    inter_wh = (inter_rb - inter_lt).clamp(min=0.)  
    '''
    wh代表交集框的width和height，使用右下角-左上角
    再次声明，需注意，因为坐标原点设置在左上角，因此右下角的x和y数值理论上均应大于左上角的相应数值
    如若做差所得为负数，则说明两框没有相交部分
    clamp(min=0.) 的作用就是只要算出来是负数，就强行把它变成 0
    ''' 
    inter_area = inter_wh[..., 0] * inter_wh[..., 1]
    '''所有交集框的高度*宽度'''
    union_area = area1[:, None] + area2[None, :] - inter_area
    '''
    计算并集的面积
    area1和area2就是之前算出的各自的面积一维张量
    这里依旧使用了广播的机制
    '''
    return inter_area / (union_area + 1e-7)
'''
当两个框面积都是0且不相交的时候，union_area = 0，此处的1e-7是防除0操作，让这种特殊情况不会报错
当然在这种情况下，inter_area的值一定为0，最终结果为0，不会影响判别
'''

# ====================== 3. 锚框生成 ======================
def multibox_prior(Hf, Wf, anchor_sizes):
    '''
    Hf 和 Wf 决定特征图的网格尺寸，将待检测图片分割成hf×wf表格，并取到每个小格的中心点作为锚框的中心
    每个格点上会铺设不同形状的锚框，锚框的形状由二维张量anchor_sizes决定，里面存储着事先写好的锚框尺寸
    Hf 和 Wf的确定标准主要基于网络结构和目标大小，与检测目标大小，下采样倍数，神经网络深度相关
    同时现代检测器通常不会只定一组 Hf 和 Wf，而是提取多个不同层级的特征图，形成多组网格，以覆盖从大到小的所有目标
    anchor_sizes依赖K-Means 聚类，通过对训练集中所有真实框（Ground Truth）的宽高进行 K-Means 聚类，找出数据集中最具代表性的 K 种长宽比和大小
    在没有条件跑聚类时，通常会按照一定的缩放比例长宽比来生成一系列锚框，以保证覆盖常见的物体形态
    '''
    S = len(anchor_sizes)
    '''获取anchor_sizes的长度，就是每个格点铺设框的数量'''
    # 每个格点的中心坐标(归一化): 第i个格点中心在 (i+0.5)/Wf 处
    cx = (torch.arange(Wf) + 0.5) / Wf
    cy = (torch.arange(Hf) + 0.5) / Hf
    '''
    arange生成0~wf/hf-1的数列
    上述操作将每个格点的中心坐标归一化为针对整张图片长或宽的百分比位置，并分别储存在cx和cy里
    '''
    cy, cx = torch.meshgrid(cy, cx, indexing="ij")
    '''二维网格化，indexing="ij"为按照先行后列生成网格'''
    centers = torch.stack([cx.reshape(-1), cy.reshape(-1)], dim=1)  # [Hf*Wf, 2]
    '''
    reshape(-1)将cx和cy拉平，torch.stack(..., dim=1)：把拉平后的 cx 和 cy在最后一个维度（列维度）咬合在一起。
    eg:
     [[0.1, 0.5, 0.9],  [[0.1, 0.1, 0.1],         [0.1, 0.5, 0.9, 0.1, 0.5, 0.9, 0.1, 0.5, 0.9]       [[0.1, 0.1],
      [0.1, 0.5, 0.9],   [0.5, 0.5, 0.5],   ->    [0.1, 0.1, 0.1, 0.5, 0.5, 0.5, 0.9, 0.9, 0.9]  ->    [0.5, 0.1], 为[Hf*Wf, 2]的二维张量
      [0.1, 0.5, 0.9]]   [0.9, 0.9, 0.9]]                                                              [0.9, 0.1],
                                                                                                      ...
    '''

    # 配对: 每个格点 × 每种形状。interleave保证顺序为 格点0的全部形状, 格点1的全部形状...
    centers = centers.repeat_interleave(S, dim=0)                   # [Hf*Wf*S, 2]
    '''沿着dim=0的行方向将每个元素复制S次，repeat_interleave 是“根据每个点拆散了复制”'''
    sizes = torch.tensor(anchor_sizes).float().repeat(Hf * Wf, 1)   # [Hf*Wf*S, 2]
    '''将锚框尺寸的列表转换为pytorch浮点型张量，再进行整体的列方向复制'''
    return torch.cat([centers, sizes], dim=1)
'''
用cat进行拼接，最终形成[Hf*Wf*S, 4]的张量
注意，这里用cat因为cat 不会增加新的维度而stack会创建一个全新的维度
最终输出的就是带有锚框中线点位置信息和大小安排的矩阵
'''
    
# ====================== 4. 分配: 谁负责谁 ======================
def assign_anchor_to_gt(anchors, gt_boxes, iou_thresh=0.5):
    '''
    anchors参数会传入上一节multibox_prior函数生成的候选框信息网
    gt_boxes参数会传入真实边界框集合，作为训练的标准答案
    iou_thresh=0.5代表iou及格线，只有当一个锚框和真实框的重叠面积超过它们并集面积的 50% 时，我们才认为这个锚框“有资格”去负责预测这个真实物体
    这个数值是一个经验值
    '''
    N = anchors.shape[0]
    '''获取锚框总数量'''
    assigned = torch.full((N,), -1, dtype=torch.long)
    '''创建一个长度为N的一维张量，-1是用来填充张量的数值，代表背景或负样本，dtype=torch.long指定张量的数据类型必须是长整型，这里存储的是真实框的索引'''
    if gt_boxes.shape[0] == 0:
        return assigned
    '''如果判断图片中没有真实框，也就没有识别的必要了，直接返回全部是负样本的矩阵即可'''
    ious = box_iou(box_center_to_corner(anchors), box_center_to_corner(gt_boxes))  
    '''使用之前定义的函数计算两组框的iou值'''
    best_iou, best_gt = ious.max(dim=1)
    '''
    dim = 1代表按照列寻找，也就是寻找针对一每一个锚框来说，与它的iou值最高的真实框的数值
    .max()方法是pytorch框架原生提供的张量方法，返回指定维度的最大值和对应的索引
    best_gt记录的就是和相应锚框取得最大iou的真实框
    '''
    pos = best_iou >= iou_thresh
    assigned[pos] = best_gt[pos]
    '''
    pos是一个布尔型张量，存放的是best_iou >= iou_thresh的判断结果
    iou_thresh = 0.5是人为设置的及格线
    pos里面存的就是每个锚框的最大值是否及格的判断结果
    在 PyTorch 中，当你在方括号里传入一个布尔张量时，它只会选出对应位置为 True 的元素
    因此现在pos里面记录的是N个锚框中哪些是可用的
    因此就从best_gt里面选取了可用的锚框对应的真实框，并赋值给assigned[pos]里面的对应位置的元素，覆盖掉-1
    assigned[pos]里面就变成了可用的锚框对应的真实框，其他位置是-1
    '''
    # 兜底规则
    for j in range(gt_boxes.shape[0]):
        if (assigned == j).sum() == 0:
            assigned[ious[:, j].argmax()] = j
    return assigned
'''
如果在所有的真实框中存在第j个真实框的布尔张量求和=0(True = 1, False = 0)，说明没有锚框分配给它
则取出 IoU 矩阵的第 j 列，这一列记录了所有锚框与当前这个真实框 j 的 IoU 值
找出这一列中最大值所在的行索引，将这个“最接近”的锚框在 assigned 数组中的值，强制修改为 j
最终返回成熟的assigned矩阵
'''
"""
    解决"哪个锚框负责学习哪个真实框"——这是标签分配问题。
    规则:
      1) 算每个锚框与每个GT的IoU;
      2) 每个锚框挑IoU最高的那个GT;
      3) IoU≥阈值才算正样本, 否则背景(-1);
      4) 兜底: 若某GT一个达标锚框都没有, 把它的最优锚框强制分配给它
         (防止小目标/奇异形状目标没有正样本可学)。
    返回: assigned [N], 每锚框负责的GT索引, -1=背景。
    """

# ====================== 5. 偏移量编码/解码 (本文件的核心!) ======================
def encode_offset(anchors, gt_boxes):
    '''
    传入 encode_offset 函数的 anchors 和 gt_boxes 参数
    是已经经过 IoU 匹配、筛选出来的正样本锚框和它们对应的真实框
    '''
    a_cx, a_cy, a_w, a_h = anchors[:, 0], anchors[:, 1], anchors[:, 2], anchors[:, 3]
    g_cx, g_cy, g_w, g_h = gt_boxes[:, 0], gt_boxes[:, 1], gt_boxes[:, 2], gt_boxes[:, 3]
    '''获得所有框的中心点xy和宽高'''
    tx = (g_cx - a_cx) / a_w
    ty = (g_cy - a_cy) / a_h
    tw = torch.log(g_w / a_w)
    th = torch.log(g_h / a_h)
    '''
    计算锚框和真实框的相对偏移量
    对于中心点的偏移进行了尺度归一化
    在宽高偏移量上取对数，是为了放大缩小的数值对称性和较为平滑的梯度(即使倍数相差很大，输出数值也可以控制)
    '''
    return torch.stack([tx, ty, tw, th], dim=-1)

def decode_offset(anchors, offsets):
    a_cx, a_cy, a_w, a_h = anchors[:, 0], anchors[:, 1], anchors[:, 2], anchors[:, 3]
    tx, ty, tw, th = offsets[:, 0], offsets[:, 1], offsets[:, 2], offsets[:, 3]
    cx = a_cx + tx * a_w
    cy = a_cy + ty * a_h
    w = a_w * torch.exp(tw)
    h = a_h * torch.exp(th)
    return torch.stack([cx, cy, w, h], dim=-1)
'''
刚才的逆操作，对偏移量进行解码
训练时采用偏移进行学习，推理时使用原值送入nms进行去重
'''

# ====================== 6. 生成训练标签 ======================
def multibox_target(anchors, batch_gts, num_classes, iou_thresh=0.5):
    '''
    此处的anchors和batch_gts都是未经IOU筛选的原始数据
    在该函数内部会调用之前写好的分配函数assign_anchor_to_gt
    值得一提的是，这里的batch_gts指的是当前批次正在处理的图片
    事实上对锚框和真实框的IOU匹配也是建立在一个批次一个批次进行的，没有办法同时对所有数据集里面的图片进行匹配
    '''
    B = len(batch_gts)
    N = anchors.shape[0]
    '''
    获取当前批次的图片数量和锚框数量
    len(batch_gts)是图片数量，真实框数量需要具体索引
    '''
    cls_t = torch.full((B, N), -1, dtype=torch.long)
    '''生成一个B×N的大矩阵，且全部用-1作为元素填充，默认为负样本，指定数据类型为长整型'''
    off_t = torch.zeros((B, N, 4))
    '''
    创建了一个包含整个批次的大张量
    对于批次中的每一张图，都有 N 个锚框，每个锚框需要 4 个数值 [tx, ty, tw, th] 来描述偏移量
    这里先用0填充，后面使用encode_offset算出真实偏移量进行填充
    '''

    pos = torch.zeros((B, N), dtype=torch.bool)
    '''创建(B, N) 的布尔型张量 pos，初始值全为 False'''
    for b in range(B):
        gt = batch_gts[b]
        if gt.shape[0] == 0:           
            continue
        '''遍历获取所有的图片的真实框，如果没有则直接进入下一轮循环，本轮保留默认值负样本'''
        gt_center = box_corner_to_center(gt[:, 1:])
        '''将真实边界框的坐标格式从“左上角+右下角”转换为“中心点+宽高”'''
        assigned = assign_anchor_to_gt(anchors, gt_center, iou_thresh)
        '''调用先前的iou计算函数进行锚框和真实框的匹配'''
        p = assigned >= 0
        '''
        负样本值为-1，因此assigned >= 0代表匹配成功，对应true
        将assigned >= 0的判断结果赋值给p，张量p里就记录了能够成功配对到锚框的图片
        '''
        pos[b][p] = True
        '''
        pos 张量记录了整个 Batch 中对于每一张图片，哪些锚框可以用于预测真实框
        通过布尔索引 p，我们将当前图片 b 中所有匹配成功的锚框位置的值更新为 True
        这在后续计算损失时，用于区分哪些锚框需要计算分类损失和回归损失
        '''
        cls_t[b][p] = gt[assigned[p], 0].long()
        '''
        assigned[p]：提取出所有正样本锚框所对应的真实框（GT）的索引
        gt[assigned[p], 0]：根据这些索引，从原始 gt 张量中提取出对应的类别 ID（即 gt 的第 0 列）
        .long()：将类别 ID 转换为长整型（int64），因为 PyTorch 的分类损失函数（如 CrossEntropyLoss）要求目标标签必须是整数类型
        最后，将这些类别 ID 赋值给分类目标张量 cls_t 中对应的位置
        cls_t里面记录的，是正样本锚框需要去预测的“真实目标类别
        '''
        off_t[b][p] = encode_offset(anchors[p], gt_center[assigned[p]])
        '''
        anchors[p]：提取出所有正样本锚框的坐标
        gt_center[assigned[p]]：提取出与这些正样本锚框匹配的真实框的中心点坐标（Center format）
        encode_offset(...)：调用编码函数，计算锚框与真实框之间的相对偏移量
        最后，将这些计算好的偏移量赋值给回归目标张量 off_t 中对应的位置
        off_t里面记录的是正样本锚框的偏移，负样本锚框保持初始值0，0只是为了占位保证张量维度统一
        损失函数里是 pos掩码决定算哪些位置；0只是占位符，不会被选中
        '''
    return cls_t, off_t, pos

# ====================== 7. NMS 与推理后处理 ======================
def nms(boxes, scores, iou_threshold=0.45):
    '''
    boxes是参与nms的所有候选框的集合[N, 4]
    scores是一个一维张量[N]，记录了每个框的置信度分数
    iou_threshold适用于判断两个框是否属于同一个目标的重叠度及格线
    '''
    if boxes.shape[0] == 0:
        return torch.tensor([], dtype=torch.long)
    '''
    在目标检测中，如果模型对当前图片的所有锚框预测都极差
    或者经过 multibox_detection 中的置信度阈值过滤（conf >= conf_thresh）后，没有任何一个框达标，那么传入 nms 的框列表就会是空的
    '''
    order = torch.argsort(scores, descending=True)
    '''
    argsort 的全称是 "argument sort"（参数排序），返回一个索引张量，比如[2, 0, 1...]
    descending=True意为降序
    '''
    keep = []
    '''准备一个空列表用于存贮筛选结果'''
    while order.numel() > 0:
        i = order[0]                             # 当前剩余置信度最高的框, 必然保留
        keep.append(i.item())
        if order.numel() == 1:
            break
        '''
        只要待测集合剩余框的数量大于0，就继续执行该循环
        当前集合的排序为降序，所以置信度最高的框唯一第一个，索引为0，一定要保留，将其append入keep中去
        剩下的框中，与本轮索引为0的框iou值大于及格线的被判定为预测同一目标，而置信度又没有已保留的框大，将被淘汰
        当待测集合中仅剩下一个框时，直接break，不参与后面的淘汰机制
        (之前没有被淘汰说明与已保留框不重合，较为独立，如果在某一轮的保留和淘汰后，待测集直接被清空则不会触发此判断)
        '''
        iou = box_iou(boxes[i:i + 1], boxes[order[1:]]).squeeze(0)
        '''
        这一步的作用是将当前已保送的最高置信度的框与剩余所有框进行IOU计算，筛选出可认为与已保送框检测相同目标的其他框
        但是因为当前框仅为一维张量[4]，而剩余框集合是二维张量[M， 4](M为剩余框数量)，无法直接进行计算
        切片操作为左闭右开，所以[i:i+1]的操作会返回一个二维张量[1, 4]，保证了张量维度的统一
        box_iou 函数内部使用了广播机制，最终返回的交集和并集形状都是 [1, M]。因此，box_iou 函数的返回值 iou 的形状也是二维的 [1, M]
        .squeeze的作用是删除张量中所有长度为 1 的维度，(0)表示只针对第 0 维进行操作
        .squeeze(0) 会把 [1, M] 变成一维的 [M]
        '''
        mask = iou <= iou_threshold              
        order = order[1:][mask]
        '''mask是[M]的布尔张量，判断是否存活，[1:][mask]代表从索引为1的框起，只保留mask中记录为True的框，其余清洗掉'''
    return torch.tensor(keep, dtype=torch.long)
'''将最终结果转换为pytorch张量返回'''

def multibox_detection(anchors, pred_offsets, pred_cls_logits, conf_thresh=0.25, nms_thresh=0.45):
    '''
    这里的anchors是没有经过iou匹配的全量原始锚框
    pred_offsets（预测的偏移量）：形状为 [N, 4] 的张量，记录了网络对每个锚框预测的相对偏移量（[tx, ty, tw, th]）
    pred_cls_logits（预测的类别原始分数）：形状为 [N, num_classes] 的张量，记录了网络对每个锚框属于各个类别的原始输出（Logits，未经过 Sigmoid 激活的原始分数）
    conf_thresh=0.25是既定常数，如果模型觉得某个框是目标的把握低于 25%，就会直接把它丢弃，认为它大概率是背景
    nms_thresh=0.45是iou阈值
    之前0.5的阈值是发生在训练阶段的，而此时置信度阈值是发生在推理阶段的，不可以混淆
    '''
    prob = torch.sigmoid(pred_cls_logits)
    '''
    pred_cls_logits是神经网络输出的原始分数，没有边界
    sigmoid是一个激活函数，作用是把任意实数强制压缩到 0 到 1 之间，转化成模型认为“该锚框属于某个类别”的概率
    '''
    conf, cls_id = prob.max(dim=1)
    '''
    在dim=1的维度寻找，也就是针对每个锚框寻找
    conf就是挑选出的最高概率即为该锚框的置信度，cls_id即最大值所在索引，表示最高概率对应的类别
    '''
    keep = conf >= conf_thresh
    if keep.sum() == 0:
        return []
    '''
    Keep为判断所得的布尔张量，存储各框置信度是否超过及格线
    若keep中全为false，则求和为0，代表模型对所有锚框均无信心，则停止程序，不再进行后续操作
    '''
    boxes = box_center_to_corner(decode_offset(anchors[keep], pred_offsets[keep]))
    '''提取通过置信度检验的锚框和其对应的预测偏移量，调用之前定义的解码函数，将预测偏移量解码(去除log等)，还原出锚框的真实中心点坐标和宽高，并进行坐标换算'''
    conf_k, cls_k = conf[keep], cls_id[keep]
    '''同样利用Keep掩码，将通过置信度检验的置信度值和预测类别提取出来'''
    idx = nms(boxes, conf_k, nms_thresh)
    '''将经过还原的候选框绝对坐标和对应置信度以及确定的重叠度及格线0.45送入先前定义的NMS函数'''
    return [(cls_k[i].item(), conf_k[i].item(), boxes[i]) for i in idx]
'''遍历 NMS 返回的存活索引 idx，把每个最终幸存框的类别、置信度、坐标打包成一个元组 (cls_id, conf, box)'''

# ====================== 演示 ======================
if __name__ == "__main__":
    print("=" * 62)
    print("演示1: 锚框生成")
    anchors = multibox_prior(5, 5, [[0.5, 0.5], [0.3, 0.6], [0.2, 0.35]])
    print(f"5×5网格 × 3种形状 = {anchors.shape[0]} 个锚框")
    print("前2个锚框 (cx, cy, w, h, 归一化):\n", anchors[:2])
    big = multibox_prior(80, 80, [[0.5, 0.5], [0.3, 0.6], [0.2, 0.35]])
    print(f"对照: 真实YOLO的P3层 80×80×3 = {big.shape[0]} 个候选框")

    print("=" * 62)
    print("演示2: 分配 + 偏移量编码 (含往返验证)")
    gts = torch.tensor([
        [0, 0.15, 0.25, 0.55, 0.85],   # GT0: 竖长的框 (cls, x1, y1, x2, y2)
        [1, 0.60, 0.35, 0.80, 0.65],   # GT1: 横宽的小框
    ])
    for j in range(2):
        gt_center = box_corner_to_center(gts[j:j + 1, 1:])
        assigned = assign_anchor_to_gt(anchors, gt_center)
        p = assigned >= 0
        best = box_iou(box_center_to_corner(anchors[p]), box_center_to_corner(gt_center)).max()
        print(f"GT{j}: {p.sum().item()} 个锚框负责, 最高IoU {best.item():.2f}")
        # 往返验证: encode 再 decode 必须精确还原 GT (应为0)
        offs = encode_offset(anchors[p], gt_center[assigned[p]])
        back = decode_offset(anchors[p], offs)
        err = (back - gt_center[assigned[p]]).abs().max().item()
        print(f"GT{j}: encode→decode 往返最大误差 {err:.2e} (应为0)")

    print("=" * 62)
    print("演示3: 造训练标签 multibox_target")
    cls_t, off_t, pos = multibox_target(anchors, [gts], num_classes=2)
    print(f"正样本总数: {pos.sum().item()} / {anchors.shape[0]}")
    print("cls_target 前5个:", cls_t[0][:5], "(-1=背景)")
    print("正样本的偏移量target示例:\n", off_t[0][pos[0]][:2])

    print("=" * 62)
    print("演示4: 模拟推理 (网络输出 → 最终框)")
    N = anchors.shape[0]
    pred_offsets = torch.randn(N, 4) * 0.2           # 背景位置的乱预测
    pred_logits = torch.full((N, 2), -10.0)          # 类别logits: 背景=极低
    for c in range(2):
        m = pos[0] & (cls_t[0] == c)
        pred_logits[m, c] = 4.0                      # 正样本位置给高置信
        pred_offsets[m] = off_t[0][m] + torch.randn(int(m.sum()), 4) * 0.02  # 真值+小噪声
    dets = multibox_detection(anchors, pred_offsets, pred_logits)
    print(f"检出 {len(dets)} 个框 (应等于GT数{len(gts)})")
    for cls_id, conf, box in dets:
        print(f"  类别{cls_id}  置信度{conf:.2f}  xyxy(像素)={box.numpy() * 256}")
    print("对照真实框(像素):\n", gts.numpy() * 256)

    print("=" * 62)
    print("演示5: 可视化——真实香蕉图上的锚框分配")
    import pandas as pd
    df = pd.read_csv("banana-detection/bananas_train/label.csv").set_index("img_name")
    row = df.loc["0.png"]
    gt_xyxy = torch.tensor([[row["xmin"], row["ymin"], row["xmax"], row["ymax"]]]).float() / 256.0
    viz_anchors = multibox_prior(8, 8, [[0.3, 0.55], [0.45, 0.35], [0.2, 0.4]])
    assigned = assign_anchor_to_gt(viz_anchors, box_corner_to_center(gt_xyxy))
    pos_v = assigned >= 0
    img = plt.imread("banana-detection/bananas_train/images/0.png")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img)
    # 全部候选锚框(浅灰, 展示"候选铺满整图") + 正样本锚框(蓝)
    for box in box_center_to_corner(viz_anchors).numpy() * 256.0:
        ax.add_patch(plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1],
                                   fill=False, color="gray", lw=0.3, alpha=0.4))
    for box in box_center_to_corner(viz_anchors[pos_v]).numpy() * 256.0:
        ax.add_patch(plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1],
                                   fill=False, color="dodgerblue", lw=1.2))
    g = gt_xyxy[0].numpy() * 256.0
    ax.add_patch(plt.Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1],
                               fill=False, color="red", lw=2))
    ax.set_title(f"锚框分配: {pos_v.sum().item()}个正样本锚框(蓝) 负责 真实框(红)")
    plt.savefig("img/anchors_banana.png", dpi=150, bbox_inches="tight")
    print("已保存 img/anchors_banana.png —— 打开它, 直观理解'分配'的含义")
