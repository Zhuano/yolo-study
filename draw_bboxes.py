import torch
import matplotlib.pyplot as plt
'''python的绘图库matplotlib.pyplot是一个用于创建静态、动态和交互式可视化的库'''

plt.figure(figsize=(8, 6)) 
'''这一段是设置画布大小，figsize是一个元组，表示画布的宽度和高度，单位是英寸
plt.figure()是创建一个新的图形，figsize参数是可选的，如果不设置，默认大小是(6.4, 4.8)英寸'''

# 读取图片
img = plt.imread('img/catdog.jpg')
'''
使用相对路径读取图片，img是一个numpy数组，shape为(高, 宽, 通道数)，通道数为3表示RGB三通道
plt.imread()是matplotlib.pyplot模块中的一个函数，用于读取图片文件，返回一个numpy数组
注意：如果图片是灰度图，shape为(高, 宽)，通道数为1；如果图片是RGBA图，shape为(高, 宽, 4)，通道数为4，分别表示红、绿、蓝和透明度
可以将img理解为一个像素数据仓库，直接打印的只会显示宽高和通道数，但是可以通过索引得到具体的像素数据
'''
im = plt.imshow(img)
'''
这一行的作用是将图片显示在画布上，im是一个AxesImage对象，表示图片的坐标轴
plt.imshow()是matplotlib.pyplot模块中的一个函数，用于显示图片，参数是一个numpy数组，返回一个AxesImage对象
im将属于numpy的数组矩阵img映射到matplotlib的坐标轴上，将像素数据翻译为颜色并和坐标对应，形成一张图片
另外，matplotlib对于numpy有强依赖，所以在源码中已经把 NumPy 导入进去了
'''
dog_bbox = [60., 45., 370., 510.]
cat_bbox = [380., 120., 600., 490.]
'''定义了两个边界框'''


'''
在训练神经网络时，模型通常更容易预测目标的中心点和相对宽高。此外，计算两个框的重合度（IoU）或者在损失函数中计算距离时，使用中心点坐标往往更直观、数学上更稳定
但是如果想把预测结果画在图片上，或者计算最终的 IoU 时，必须知道左上角和右下角的绝对坐标
'''
def box_corners_to_center(boxes):
    '''boxes是形式参数，接受一个二维张量(N, 4)分别代表框的数量是4个关键数据'''
    x1, y1, x2, y2 = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
    '''
    这一行的作用是把一个包含 N 个框的二维张量，拆分成 4 个独立的一维张量，分别存放所有框的对应坐标
    :表示全部，x1表示取出所有框的所有行的第0列，结果是一个长度为N的一维张量，以此类推
    '''
    cx = (x1 + x2)/2
    cy = (y1 + y2)/2
    w = x2 - x1
    h = y2 - y1
    '''对所有对应位置的数据进行统一操作'''
    return torch.stack((cx, cy, w, h), dim=-1)
'''
打包操作，将4个独立的一维张量拼接回二维张量
torch.stack 是沿着一个新的维度将多个张量拼接在一起
dim=-1：-1 代表最后一个维度。这意味着它会把这 4 个张量作为“列”拼在一起
'''

def box_center_to_corners(boxes):
    """中心(cx,cy,w,h) → 角点(x1,y1,x2,y2)"""
    cx, cy, w, h = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
    x1 = cx - 0.5*w
    y1 = cy - 0.5*h
    x2 = cx + 0.5*w
    y2 = cy + 0.5*h
    return torch.stack((x1, y1, x2, y2), dim=-1)
'''理解同上'''


def bbox_to_rect(bbox, color):
    """将之前定义的边界框坐标列表，转化为 matplotlib 能够识别并绘制的矩形图形对象(Patch)"""
    x1, y1, x2, y2 = bbox
    '''bbox就是传入的框的四个关键数据组成的列表'''
    return plt.Rectangle(
        xy=(x1, y1),
        width=x2-x1,
        height=y2-y1,
        fill=False, edgecolor=color, linewidth=2
    )
'''返回一个patch对象'''


# 画上框
im.axes.add_patch(bbox_to_rect(dog_bbox, 'blue'))
im.axes.add_patch(bbox_to_rect(cat_bbox, 'red'))
'''
利用定义的bbox_to_rect函数将bbox转化为patch对象
用im.axes找到图片所在坐标系，后用add_patch方法将矩形对象贴在图片上
'''

# 修改输出路径，保存到img文件夹内
plt.savefig("img/out_bbox.png", dpi=150, bbox_inches='tight')
'''保留路径，图片分辨率，紧凑裁剪'''
plt.close()
'''释放当前图片占用内存'''
print("图片已保存到 img/out_bbox.png")
