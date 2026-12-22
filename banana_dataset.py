import os
'''os的作用是python与操作系统沟通的桥梁，用于找文件，安全拼接路径和文件名'''
import pandas as pd
'''负责打标签，处理表格数据如csv，excel等'''
import numpy as np
'''处理多维数组和进行高效运算'''
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader
'''从torch.untils.data里面引入Dataset, DataLoader类'''

def read_data_bananas(is_train=True):
    '''默认是true，即在不传参数的时候默认读取训练集，当传入False的时候读取验证集'''
    data_dir = "./banana-detection"
    '''dir是direction数据目录，为了提升代码复用高内聚而专门定义的变量'''
    sub_dir = 'bananas_train' if is_train else 'bananas_val'
    '''又参数控制的读取选择由此三元表达式控制'''
    csv_fname = os.path.join(data_dir, sub_dir, 'label.csv')
    '''
    用os拼接出标签文件路径fname就是file name
    主目录+子目录+文件名，可以依据sub的变换自动更改，同时迎合不同操作系统
    '''

    csv_data = pd.read_csv(csv_fname)
    '''用到pandas库里面的read_csv方法，根据已经拼接好的文件名将硬盘上的csv文件读取到内存中并转化为一个二维表格对象'''
    csv_data = csv_data.set_index('img_name')
    '''将表格中img_name这一列设置为index行索引'''

    # 1. 收集所有的图片绝对路径
    img_paths = []
    for img_name in csv_data.index:
        img_path = os.path.join(data_dir, sub_dir, 'images', img_name)
        img_paths.append(img_path)
        '''
        创建一个空数组paths，遍历存储在csv文件里面的所有图片数据，将每张图对应的name数据通过append方法加入到paths数组当中
        存储的是name而不是图片本身，用到的时候再根据name去寻找，能够减少内存的占用量
        '''

    # 2. 提取标签并归一化
    targets = csv_data.values
    '''
    values在pandas中就是除了index(索引)和columns(列名)以外的部分
    这里提取了表格中的纯数据矩阵，targets是(N, 5)的二维张量，N是图片数量，5是label，x12，y12
    '''
    # expand_dims: (N,5) → (N,1,5)；除以256归一化到0~1比例坐标
    labels = np.expand_dims(np.array(targets, dtype=np.float32), 1) / 256.0
    '''
    np就是numpy，在头文件引入的时候定义的
    np.array(targets, dtype=np.float32将csv文件读取出的数据强制转换为32位浮点数，对深度学习模型计算更友好
    np.expand_dims(..., 1)就是在1(即列的位置)插入一个新的维度，是目标数量占位符，由(N, 5)变为(N, 1, 5)
    习惯性把目标数量放在前面，具体数据放到后面
    / 256.0是归一化操作，除以图片的边长将坐标压缩在0-1之间，使得模型不受限于分辨率，用比例而非数值表示位置
    这里将类别也参与到了归一化当中，这样做其实是不正确的，如果类别是1，2，3这类数字，除以256再转化为long之后会导致信息丢失，只是这里类别设置为0，且只有一类数据，所以不会有问题
    真正正确的做法见banana_to_yolo.py:35，类别不参与归一化（cls 单独 int 取出）
    '''
    '''
    在实际的工程实践中，若不同的图片中有不同的目标数量，那么这里的数字将会选取目标数量最多的图片中的相应数值
    而其他目标数量较少的图片中会用Padding填充空目标或假目标，以此来达到矩阵对齐的效果
    此处由于所有图片中仅有一个目标，所以直接写死为1
    如果出现了不同图片中目标数量不同的情况，在读取CSV时只做归一化不做维度拓展
    将每张图的标签作为一个独立的数组装进列表当中
    在DataLoader打包时进行padding填充对齐，调用collate_fn函数通过自定义进行对齐
    需要注意的是，最终在计算损失函数Loss时，必须将假目标忽略掉
    '''

    return img_paths, labels
'''这个函数的作用就是读取CSV表格，并将目录和摘要分类整理，最终以数组的形式向外递交，没有整理像素数据，节省内存'''


class BananasDataset(Dataset):
    '''
    定义Dataset抽象类的子类，Dataset的子类必须重写__len__()方法和__getitem__()方法
    两边加下划线的方法称作魔术方法或双下方法，可以避免命名冲突，同时在解释器遇到特定语法的时候会自动调用双下方法
    __init__()是初始化方法，类似构造函数，起到准备数据的作用，在该方法中调用了之前定义的read_data_bananas函数进行了数据的准备
    __init__()虽然不是强制要求写的，不重写也能编译通过，但是父类的init函数是空函数，只有一个pass，不干活，所以一般情况下也必须重写
    __len__()方法返回数据集样本总数
    __getitem__()是索引获取方法，定义通过索引获取单个样本的逻辑
    '''
    def __init__(self, is_train):
        # 只保存路径和标签，内存占用极小
        self.img_paths, self.labels = read_data_bananas(is_train)
        print(f'read {len(self.img_paths)} {"training" if is_train else "validation"} examples')
        '''格式化输出，read 图片张数 training/validation examples用于提示'''

    def __getitem__(self, idx):
        ''' self代表正在被操作的实例对象本身，idx代表访问对象的索引，用于精准提取数据 '''
        img_path = self.img_paths[idx]
        img = plt.imread(img_path)
        '''
        在方法内部新定义img_path和img变量，作用分别是精准提取和将numpy数组转化成img图片
        之前定义过同名变量，但是他们的作用域不同，完全是两个变量，互不干扰
        '''

        # 统一处理图片格式
        # png: float 0-1； jpg: uint8 0-255
        if img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        else:
            img = img.astype(np.float32)
            '''
            之前在read_data_bananas里面归一化的是坐标，而在此处归一化的是像素，不要搞混
            在计算机中，普通的 JPG 图片被读取后，像素值通常是 uint8（无符号 8 位整数），范围是 0 到 255
            而某些 PNG 图片（尤其是带有透明度或特殊处理的）被读取后，可能直接就是 float32（32 位浮点数），范围已经是 0.0 到 1.0。
            对像素的归一化体现代码的健壮性
            '''

        # H,W,C → C,H,W (PyTorch标准格式)
        img = img.transpose(2, 0, 1)
        '''
        这行代码的作用是通道维度转换
        使用 plt.imread 或 OpenCV 读取一张彩色图片时，返回的 NumPy 数组默认形状是 (Height, Width, Channels)
        PyTorch 的底层计算（尤其是卷积层 nn.Conv2d）要求输入的图片张量形状必须是 (Channels, Height, Width)
        transpose 是 NumPy 中用来“调换维度顺序”的方法。括号里的数字代表原始维度的索引
        具体翻译为：把原来的第 3 个维度挪到第 1 个位置，原来的第 1 个维度挪到第 2 个位置，原来的第 2 个维度挪到第 3 个位置
        '''
        
        # 获取对应的标签
        label = self.labels[idx]
        '''
        在之前的函数定义里可见，label就是训练集中用values提纯的具体数据集targets经过归一化的产物
        用idx索引定位具体个体，作为训练的标准答案进入backwards()进行优化
        '''
        
        # 返回张量
        return torch.from_numpy(img), torch.from_numpy(label)
    '''
    交付两组数据
    torch.from_numpy方法将numpy数组转化为pytorch的tensor张量
    返回的 img 会被自动堆叠成形状为 [Batch_Size, C, H, W] 的 4D 张量（送入模型计算）
    返回的 label 会被自动堆叠成形状为 [Batch_Size, 1, 5] 的 3D 张量（送入损失函数 Loss 计算）
    '''

    def __len__(self):
        return len(self.img_paths)


def load_data_bananas(batch_size):
    '''
    把BananasDataset 数据集，包装成 PyTorch 训练模型时可以直接使用的数据迭代器
    DataLoader与Dataset不同，是一个实类，作为Dataset 的 “搬运工、打包器”
    把 Dataset 拿出来的单个样本，组装成 batch，还可以做打乱、多线程加载
    '''
    train_iter = DataLoader(BananasDataset(is_train=True), batch_size, shuffle=True)
    '''
    加载训练集，传入is_train=True，batch_size代表单批次样本量，shuffle=True代表打乱顺序
    当然，在read_data_bananas函数中，is_train默认为True，因此对于训练集的参数而言可以将is_train=True省去，此处为了可读性保留
    '''
    val_iter = DataLoader(BananasDataset(is_train=False), batch_size)
    '''没有shuffle默认为False，因为验证没有必要打乱顺序'''
    return train_iter, val_iter
'''
这个函数是连接“静态数据集”和“动态训练循环”的桥梁
它通过 DataLoader 实现了批量加载（Batching）、数据打乱（Shuffling）和多线程预读取等高级工程特性
手动管理内存，就能高效地进行模型训练
'''


# 测试代码保持不变，可以直接运行验证
if __name__ == "__main__":
    '''
    if __name__ == "__main__": 是 Python 的入口守卫（Entry Point Guard），用于区分文件是“直接运行”还是“被导入”
    当直接运行这个文件时，Python 解释器会自动把当前文件的 __name__ 变量赋值为 "__main__"
    判断成立时，缩进在这个 if 下面的所有代码都会被执行
    Python 解释器在导入模块时，也会把这个文件里的代码从头到尾执行一遍
    但此时，这个文件的 __name__ 变量会被自动赋值为文件名本身，判断文件名本身!=main，因此不执行
    '''
    batch_size, edge_size = 256, 256
    '''
    定义批次样本大小和图片边缘长度
    batch = 256是结合硬件加速，显存和速度综合考量得到的结果
    '''
    train_iter, _ = load_data_bananas(batch_size)
    '''
    用train_iter接收了load_data_bananas返回的训练集迭代器
    本代码只用于验证训练集的数据管道是否正常，暂时用不到验证集，用_占位接收验证集迭代器进行忽略
    '''
    batch = next(iter(train_iter))
    '''
    定义batch变量，用于承载该批次样本的数据
    train_iter是DataLoader类的实例化对象训练集迭代器，next()函数和iter()函数是python的内置函数
    iter()负责启动激活，当train_iter作为参数传给iter函数，python会调用 train_iter 这个对象内部的 __iter__() 魔术方法，将它变为一个真正的迭代器
    拿到迭代器后，内置函数 next() 会在后台自动去调用这个迭代器内部的 __next__() 魔术方法
    这个 __next__() 方法内部，又会去触发 BananasDataset 类中的 __getitem__() 方法，去硬盘上读取 256 张图片，打包成一个 Batch 返回
    '''

    # 取前10张可视化
    imgs = batch[0][0:10].permute(0, 2, 3, 1).numpy()
    '''
    batch[0][0:10]从包含 256 张图片的 Batch 中，只截取前 10 张图，且每张图只截取DataLoader中打包的元组的第一个元素，也就是图片数据
    .permute(0, 2, 3, 1)将__getitem__ 里写的 img.transpose(2, 0, 1)程序倒置回来，多了一个参数因为多了一个batch_size
    .numpy()将 PyTorch 的 Tensor 转回 NumPy 数组，因为 matplotlib 的画图函数只认 NumPy 格式
    '''
    labels = batch[1][0:10].numpy()
    '''与上同理'''

    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    '''
    plt.subplots会返回两个对象，分别是总画板和子图对象
    plt.subplots(2, 5)：创建一个包含 2 行 5 列的画布网格，刚好可以放下我们要画的 10 张图，figsize=(10, 4) 设定了画布的长宽比例
    '''
    axes = axes.flatten()
    '''
    subplots 返回的 axes 是一个 2行5列 的二维数组
    flatten() 将其拍平成一个包含 10 个元素的一维列表
    这样我们在后续循环时，就可以像遍历普通列表一样，依次拿到每一个子图
    '''
    for ax, img, lab in zip(axes, imgs, labels):
        ax.imshow(img)
        '''将img这个numpy数组真实渲染在画布上'''
        x1, y1, x2, y2 = lab[0][1:5] * edge_size
        '''
        前面的标签形状 [256, 1, 5]。lab[0] 提取出当前这一张图的标签（形状 [1, 5]）
        [1:5] 则是切出后面的 4 个坐标值（x1, y1, x2, y2），排除了第一个类别值
        之前的坐标做了归一化处理，这里重新乘以edge_size进行了还原
        '''
        rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="white", lw=2)
        ax.add_patch(rect)
        '''画出矩形框，在draw_bboxes.py里面写过具体内容'''
        ax.axis('off')
        '''隐藏坐标轴'''

    plt.savefig("img/banana_show.png", bbox_inches="tight")
    print("可视化图片保存 img/banana_show.png")
    '''保存图片路径，输出提示'''