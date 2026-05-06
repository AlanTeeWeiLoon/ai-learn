import numpy as np
# matplotlib 的绘图模块
import matplotlib.pyplot as plt
# 从实验工具库导入绘图函数
from lab_utils_uni import plt_intuition, plt_stationary, plt_update_onclick, soup_bowl
import os

# 设置绘图样式，使用当前文件夹下的 deeplearning.mplstyle
plt.style.use(os.path.join(os.path.dirname(__file__), 'deeplearning.mplstyle'))


# 训练数据集
x_train = np.array([1.0, 2.0])           # 输入特征：房屋面积（单位：1000平方英尺）
y_train = np.array([300.0, 500.0])       # 目标值：房屋价格（单位：1000美元）


def compute_cost(x, y, w, b): 
    """
    计算线性回归的成本函数（均方误差 MSE）
    
    这个函数衡量模型预测值与实际值之间的偏差程度。
    成本越小，说明模型拟合得越好。
    
    Args:
      x (ndarray (m,)): 输入特征，m 个训练样本
      y (ndarray (m,)): 实际目标值
      w, b (scalar): 模型参数，w 是斜率，b 是截距
    
    Returns:
        total_cost (float): 使用参数 w, b 对数据的总成本
    """
    # 获取训练样本个数
    m = x.shape[0] 
    
    # 初始化成本累计器
    cost_sum = 0 
    
    # 对每个训练样本，计算预测误差的平方
    for i in range(m): 
        # f_wb 是模型对第 i 个样本的预测值
        f_wb = w * x[i] + b
        
        # cost 是实际值 y[i] 与预测值 f_wb 的差的平方
        # (f_wb - y[i]) 是误差（residual）
        # ** 2 表示平方，把所有误差都变成正数，且大误差的权重更大
        cost = (f_wb - y[i]) ** 2
        
        # 把这个样本的成本加到总成本中
        cost_sum = cost_sum + cost
    
    # 计算平均平方误差（MSE）
    # 1/(2*m) 是标准的成本函数归一化系数
    # - 除以 m：对训练样本数量进行平均，使成本与样本数量无关
    # - 除以 2：简化梯度下降时的数学形式，不影响最优解
    total_cost = (1 / (2 * m)) * cost_sum  

    return total_cost

# 绘制成本函数的直观图像，显示不同的 w, b 参数如何影响成本
plt_intuition(x_train, y_train)

# 使用更多的训练样本重新定义数据集
x_train = np.array([1.0, 1.7, 2.0, 2.5, 3.0, 3.2])
y_train = np.array([250, 300, 480, 430, 630, 730])

# 关闭所有打开的绘图窗口
plt.close('all') 

# 绘制静态的成本函数等高线图和数据点
# fig：图形对象，ax：坐标轴对象，dyn_items：动态元素
fig, ax, dyn_items = plt_stationary(x_train, y_train)

# 创建交互式更新器，允许点击图上的点来更新模型参数和成本
updater = plt_update_onclick(fig, ax, x_train, y_train, dyn_items)

# 绘制 3D 成本函数曲面（汤碗形状），更直观地显示成本的最小值
soup_bowl()

"""
重点知识点：
1. 成本函数 compute_cost 是线性回归的核心，用于评估模型的性能。
2. 成本函数的定义是平均平方误差（MSE），通过对每个训练样本的预测误差进行平方和平均来计算。
3. 通过绘制成本函数的图像，可以直观地理解不同参数 w 和 b 如何影响模型的性能，以及成本函数的形状。
4. 交互式图像可以帮助我们更好地理解成本函数的优化过程，看到参数调整如何影响成本。
5. 3D 成本函数曲面（汤碗形状）展示了成本函数的全局最小值位置，帮助我们理解优化算法的目标。

直观理解：
成本函数像一个"汤碗"形状的曲面
最底部就是最优的 w 和 b 参数
我们的目标是找到使成本最小的参数
"""