'''
这段代码的核心功能是将目标检测数据集的标签格式，从 CSV 格式批量转换为 YOLO 模型所需的 TXT 格式，并且内置了非常严谨的验证机制
'''
import os
import numpy as np
import pandas as pd

data_dir = "banana-detection"
EDGE = 256.0   
'''
定义两个全局变量，分别用来存储数据集根目录的名称和图片边长
显式使用 256.0 可以强制保证后续所有的除法运算都是浮点数除法，避免任何潜在的整数截断问题
'''

def convert(split, sub):
    '''split用于在控制台打印提示信息，sub是具体的子文件夹的名称'''
    csv_path = os.path.join(data_dir, sub, "label.csv")
    df = pd.read_csv(csv_path)
    '''os拼接路径，pd.read读取'''
    label_dir = os.path.join(data_dir, sub, "labels")
    os.makedirs(label_dir, exist_ok=True)
    '''
    创建用于存放转换后 TXT 文件的 labels 文件夹
    exist_ok=True 表示如果文件夹已存在则不会报错
    '''
    n = 0
    '''初始化计数器，用来记录转换标签文件数量'''
    for _, row in df.iterrows():
        '''
        逐行遍历csv文件中的数据
        .iterrows()会把表格 df 变成一个个“行”来依次返回
        该方法会返回行号索引和该行数据，用_占位表示不需要索引，进行丢弃
        '''
        img_name = row["img_name"]
        cls = int(row["label"])
        '''
        获取该行的图片名字和类别索引，提取label并强转为int
        因为yolo中label必须为自然数，这个操作是为了防止将类别写作了字符串
        '''
        cx = (row["xmin"] + row["xmax"]) / 2 / EDGE
        cy = (row["ymin"] + row["ymax"]) / 2 / EDGE
        w  = (row["xmax"] - row["xmin"]) / EDGE
        h  = (row["ymax"] - row["ymin"]) / EDGE
        '''对坐标进行归一化'''
        stem = os.path.splitext(img_name)[0]
        '''提取文件名，用[0]消除后缀，用于生成对应的.txt标签'''
        with open(os.path.join(label_dir, stem + ".txt"), "w") as f:
            '''
            os.path.join(label_dir, stem + ".txt")：拼接出文件的完整保存路径
            w: 代表写入(write)模式，如果这个文件不存在，Python 会自动创建它；如果已经存在，会清空里面的旧内容重新写入
            open(...): 告诉 Python 去硬盘上找到指定路径的文件，如果文件不存在，就新建一个，上面的路径和w都是open的参数
            as f: 给这个文件起个临时的代号叫f，接下来在代码里，只要用到 f，就代表正在操作这个文件
            with: 只要代码执行完 with 缩进块，Python 就会自动帮你关闭文件，不需要手动写 f.close()，非常安全
            '''
            f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
            '''将计算好的数据写入txt文件，坐标保留六位小数'''
        n += 1
        '''计数器+1'''
    print(f"{split}: 转换 {n} 个标签")
    '''打印转换提示'''

convert("train", "bananas_train")
convert("val", "bananas_val")
'''调用刚刚定义的函数进行转换'''

# ---- 验证1: 抽查csv第1行, 和txt对比 (手算核对) ----
df0 = pd.read_csv(os.path.join(data_dir, "bananas_train", "label.csv"))
r = df0.iloc[0]
print("csv第1行(手算用):", r["label"], r["xmin"], r["ymin"], r["xmax"], r["ymax"])
'''
.iloc：Pandas 中专门用来按“位置（索引）”提取数据的方法（iloc 是 integer location 的缩写）
提取第一行数据并print出来手算验证
'''
with open(os.path.join(data_dir, "bananas_train", "labels",
                       os.path.splitext(r["img_name"])[0] + ".txt")) as f:
    print("txt第1行(对比用):", f.read().strip())
    '''
    打开刚刚生成的txt文件，读取其中的数据输出img_name索引为0的第一行的数据
    用.strip()清楚空白字符保证美观清晰
    将手算的归一化坐标数据和txt中算好的进行对比检验代码和数据是否无误
    '''

# ---- 验证2: 所有坐标必须在[0,1]内, 且数量正确 ----
all_rows = []
for sub in ["bananas_train", "bananas_val"]:
    d = os.path.join(data_dir, sub, "labels")
    '''外层遍历，sub分别代表训练集和验证集，两个集合中的数据都要检验'''
    for fn in os.listdir(d):
        '''内层遍历，用listdir方法列出所有数据'''
        with open(os.path.join(d, fn)) as f:
            all_rows.append([float(x) for x in f.read().split()])
            '''
            os拼接d和fn，并打开
            f.read().split()读取内容并分割，.split()不传参数默认按照空白字符劈开字符串
            float(x) for x in 将所有内容去除全部转换为浮点数再放回去，得到纯数字列表
            用append写入all_rows
            '''
arr = np.array(all_rows)
'''转化为多维数组'''
print(f"标签总数: {len(arr)} (应为1100)")
print(f"范围检查: cx[{arr[:,1].min():.3f},{arr[:,1].max():.3f}] "
      f"cy[{arr[:,2].min():.3f},{arr[:,2].max():.3f}] "
      f"w[{arr[:,3].min():.3f},{arr[:,3].max():.3f}] "
      f"h[{arr[:,4].min():.3f},{arr[:,4].max():.3f}] (全在0~1内为正常)")
'''只拿出各数据所有行的极端值看是否符合要求，更快捷'''
