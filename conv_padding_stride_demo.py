import torch
import torch.nn as nn


def comp_conv2d(conv2d, X):
    X = X.reshape((1, 1) + X.shape)
    Y = conv2d(X)
    return Y.reshape(Y.shape[2:])  
'''这段的意义是将输入张量X reshape成四维张量，批量大小为1，通道数为1，高度和宽度分别为X的高度和宽度
+代表连接两个元组，(1, 1) + X.shape就是一个四维元组，表示四维张量的形状
然后将四维张量X输入到conv2d对象中，得到输出张量Y，最后将输出张量Y reshape成二维张量，去掉批量大小和通道数的维度'''

conv2d = nn.Conv2d(1, 1, kernel_size=3, padding=1)
X = torch.rand(8, 8)
comp_conv2d(conv2d, X).shape
'''这种情况是卷积核大小为3，填充为1，步幅为1的二维卷积运算
最终输出张量的形状为(8, 8)，和输入张量的形状相同'''


conv2d = nn.Conv2d(1, 1, kernel_size=3, padding=1, stride=2)
comp_conv2d(conv2d, X).shape
'''这种情况是卷积核大小为3，填充为1，步幅为2的二维卷积运算
最终输出张量的形状为(4, 4)，和输入张量的形状不同，因为步幅为2，输出张量的高度和宽度都减半了'''


conv2d = nn.Conv2d(1, 1, kernel_size=(3, 5), padding=(0, 1), stride=(3, 4))
comp_conv2d(conv2d, X).shape
'''这种情况是卷积核大小为(3, 5)，填充为(0, 1)，步幅为(3, 4)的二维卷积运算
最终输出张量的形状为(2, 2)，和输入张量的形状不同，因为步幅为(3, 4)，输出张量的高度和宽度都减小了'''