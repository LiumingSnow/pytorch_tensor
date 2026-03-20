from idlelib.pyshell import usage_msg

import torch
import numpy as np

#torch.tensor()用特定的输入数据创建一个新的张量。
def dm01():
    # 场景一：标量张量
    t1=torch.tensor(10)
    print(f't1:{t1},type:{type(t1)}')
    print('-' * 30)

    # 场景二：二维列表 -> 张量
    t2=torch.tensor([[1,2,3],[4,5,6]])
    print(f't2:{t2},type:{type(t2)}')
    print('-' * 30)

    # 场景三：numpy np 数组 -> 张量
    data=np.random.randint(0,10,size=(2,3))
    t3=torch.tensor(data,dtype=torch.float)
    print(f't3:{t3},type:{type(t3)}')
    print('-' * 30)

    '''
    # 场景四：尝试直接创建 指定维度（例如：2行3列）张量)
    t4=torch.tensor(2,3)
    print(f't4:{t4},type:{type(t4)}')
    print('-' * 30)
    '''
    #报错

#torch.Tensor()根据形状创建张量，也可以用来创建指定数据的张量
def dm02():
    # 场景一：标量张量
    t1 = torch.Tensor(10)
    print(f't1:{t1},type:{type(t1)}')
    print('-' * 30)

    # 场景二：二维列表 -> 张量
    t2 = torch.Tensor([[1, 2, 3], [4, 5, 6]])
    print(f't2:{t2},type:{type(t2)}')
    print('-' * 30)

    # 场景三：numpy np 数组 -> 张量
    data = np.random.randint(0, 10, size=(2, 3))
    t3 = torch.Tensor(data) #torch.Tensor()不能指定类型
    print(f't3:{t3},type:{type(t3)}')
    print('-' * 30)


    # 场景四：尝试直接创建 指定维度（例如：2行3列）张量
    t4=torch.Tensor(2,3)
    print(f't4:{t4},type:{type(t4)}')
    print('-' * 30)

#演示：torch.IntTensor()、torch.FloatTensor、torch.DoubleTensor 创建指定数据的张量
def dm03():
    # 场景一：标量张量
    t1 = torch.IntTensor(10)
    print(f't1:{t1},type:{type(t1)}')
    print('-' * 30)

    # 场景二：二维列表 -> 张量
    t2 = torch.IntTensor([[1, 2, 3], [4, 5, 6]])
    print(f't2:{t2},type:{type(t2)}')
    print('-' * 30)

    # 场景三：numpy np 数组 -> 张量
    data = np.random.randint(0, 10, size=(2, 3))
    t3 = torch.IntTensor(data)
    print(f't3:{t3},type:{type(t3)}')
    print('-' * 30)

    # 场景四：如果类型不匹配，会尝试自动转换类型
    data = np.random.randint(0, 10, size=(2, 3))
    t4 = torch.FloatTensor(data)  # 自动转换为浮点数
    print(f't4:{t4},type:{type(t4)}')
    print('-' * 30)

    ##################################################################

def dm04():
    # 场景一：使用torch.ones()和torch.ones_like创建全一张量
    t1 = torch.ones(2, 3)#创建一个2行3列的全一张量
    print(f't1:{t1},type:{type(t1)}')
    print('-' * 30)

    #t2: 三行两列
    t2=torch.tensor([[1,2],[3,4],[5,6]])
    print(f't2:{t2},type:{type(t2)}')
    print('-' * 30)

    #t3:->基于t2的形状创建一个全一张量
    t3=torch.ones_like(t2)
    print(f't3:{t3},type:{type(t3)}') #3行两列的全一矩阵
    print('*' * 30)

    # 场景二：使用torch.zeros()和torch.zeros_like创建全0张量
    t1 = torch.zeros(2, 3)  # 创建一个2行3列的全一张量
    print(f't1:{t1},type:{type(t1)}')
    print('-' * 30)

    # t2: 三行两列
    t2 = torch.tensor([[1, 2], [3, 4], [5, 6]])
    print(f't2:{t2},type:{type(t2)}')
    print('-' * 30)

    # t3:->基于t2的形状创建一个全一张量
    t3 = torch.zeros_like(t2)
    print(f't3:{t3},type:{type(t3)}')  # 3行两列的全一矩阵
    print('*' * 30)

    # 场景三：使用torch.full()和torch.full_like创建全为指定值张量
    t1 = torch.full((2, 3), fill_value=255)  # 创建一个2行3列的全255张量
    print(f't1:{t1},type:{type(t1)}')
    print('-' * 30)

    # t2: 三行两列
    t2 = torch.tensor([[1, 2], [3, 4], [5, 6]])
    print(f't2:{t2},type:{type(t2)}')
    print('-' * 30)

    # t3:->基于t2的形状创建一个全255张量
    t3 = torch.full_like(t2, fill_value=255)
    print(f't3:{t3},type:{type(t3)}')  # 3行两列的全255矩阵
    print('*' * 30)

##################################################################

# 创建线性张量
def dm05():
    # 场景一：使用torch.arange()创建指定范围的张量
    t1=torch.arange(0,10,2) #从0到10，步长为2
    print(f't1:{t1},type:{type(t1)}')
    print('-' * 30)

    # 场景二：使用torch.linspace()创建线性张量->等差数列
    t2=torch.linspace(1,10,5)  #从1到10，等差数列，包含5个元素
    print(f't2:{t2},type:{type(t2)}')
    print('-' * 30)

# 创建随机张量
def dm06():
    # step1:设置随机种子
    # torch.initial_seed() #获取6当前随机种子
    torch.manual_seed(3) #设置随机种子

    # step2：创建随机张量
    # 场景一：创建均匀分布的(0,1)随机张量
    t1=torch.rand(size=(2,3)) #创建一个2行3列的均匀分布随机张量
    print(f't1:{t1},type:{type(t1)}')
    print('-' * 30)

    # 场景二：使用torch.randn()创建标准正态分布的随机张量
    t2=torch.randn(2,3) #创建一个2行3列的标准正态分布随机张量
    print(f't2:{t2},type:{type(t2)}')
    print('-' * 30)

    # 场景三：使用torch.randint()创建指定范围的整数随机张量
    t3=torch.randint(0,10,size=(2,3)) #创建一个2行3列的0到10之间的整数随机张量
    print(f't3:{t3},type:{type(t3)}')
    print('-' * 30)

###########################################################

def dm07():
    # 场景一：直接创建指定类型的张量
    t1=torch.tensor([1,2,3,4,5],dtype=torch.float) #创建一个包含整数的张量，但指定为浮点类型
    print(f't1:{t1},(元素)类型：type:{type(t1)},(张量)类型：dtype:{t1.dtype}')
    print('-' * 30)

    #场景二：创建好张量后->转换类型
    #思路一：type()方法
    t2=t1.type(torch.int16) #将t1转换为int16类型
    print(f't2:{t2},(元素)类型：type:{type(t2)},(张量)类型：dtype:{t2.dtype}')
    print('-' * 30)
    #思路二：half()/float()/double()/int()/long()/short()方法
    print(t2.half()) #float16
    print(t2.float()) #float32(默认)
    print(t2.double()) #float64
    print(t2.int()) #int32
    print(t2.long()) #int64(默认)
    print(t2.short()) #int16

if __name__ == '__main__':
    #dm01()
    #dm02()
    #dm03()
    #dm04()
    #dm05()
    #dm06()
    dm07()