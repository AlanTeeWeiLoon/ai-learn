import numpy as np # 导入 numpy，用于数值计算和数组操作。
import matplotlib.pyplot as plt # 导入 matplotlib.pyplot，用于绘图和可视化。
import os # 导入 os 模块，用于处理文件路径等操作。

# 下面这行是设置绘图样式，使用当前文件夹下的 deeplearning.mplstyle
plt.style.use(os.path.join(os.path.dirname(__file__), 'deeplearning.mplstyle'))

# 这是一个简单的数据集 x 和 y，用于展示散点图
x = [5, 7, 8, 7, 2, 17, 2, 9, 4, 11, 12, 9, 6]
y = [99, 86, 87, 88, 111, 86, 103, 87, 94, 78, 77, 85, 86]

# 将原始数据绘制成散点图，观察数据分布
plt.scatter(x, y)
plt.show()

# x_train 是输入特征，表示房屋面积（单位：1000平方英尺）
# y_train 是目标值，表示价格（单位：1000美元）
x_train = np.array([1.0, 2.0])
y_train = np.array([300.0, 500.0])
print(f"x_train = {x_train}")
print(f"y_train = {y_train}")

# 打印数组形状，x_train.shape 返回 (2,), 表示有 2 个训练样本
print(f"x_train.shape: {x_train.shape}")
m = x_train.shape[0]
print(f"Number of training examples is: {m}")

# 另一种获取训练样本个数的方式，结果相同
m = len(x_train)
print(f"Number of training examples is: {m}")

# 选择第 i 个训练样本，i=0 表示第一个样本
i = 0  # 改成 1 可以查看第二个样本

x_i = x_train[i]
y_i = y_train[i]
print(f"(x^({i}), y^({i})) = ({x_i}, {y_i})")

# 绘制训练数据点，红色 x 表示真实数据点
plt.scatter(x_train, y_train, marker='x', c='r')
plt.title("Housing Prices")
plt.ylabel('Price (in 1000s of dollars)')
plt.xlabel('Size (1000 sqft)')
plt.show()

# 这是我们假设的线性模型参数 w 和 b
w = 200 # w 是权重，表示每增加 1000 平方英尺，价格增加多少千美元  - 斜率
b = 100 # b 是偏置，表示当房屋面积为 0 时的价格（虽然在实际中不太合理，但这是模型的一个参数）- 截距
print(f"w: {w}")
print(f"b: {b}")


def compute_model_output(x, w, b): 
    """
    线性回归预测函数
    Computes the prediction of a linear model.

    对每个输入 x[i]，计算 w * x[i] + b。
    Args:
      x (ndarray (m,)): Data, m examples.
      w,b (scalar): model parameters.

    返回一组预测值 f_wb。
    Returns:
      f_wb (ndarray (m,)): model prediction.
    """
    m = x.shape[0]
    f_wb = np.zeros(m)
    for i in range(m):
        # 对每个训练样本，计算线性回归的预测值 f_wb = w * x + b
        f_wb[i] = w * x[i] + b
    return f_wb

# 计算模型对 x_train 的预测值
tmp_f_wb = compute_model_output(x_train, w, b)

# 将模型预测值作为直线绘制出来
plt.plot(x_train, tmp_f_wb, c='b', label='Our Prediction')
# 再把实际数据点绘制出来，方便对比
plt.scatter(x_train, y_train, marker='x', c='r', label='Actual Values')
plt.title("Housing Prices")
plt.ylabel('Price (in 1000s of dollars)')
plt.xlabel('Size (1000 sqft)')
plt.legend()
plt.show()

# 现在用相同的参数 w 和 b 对一个新的房屋面积做预测
w = 200 # w 是权重，表示每增加 1000 平方英尺，价格增加多少千美元 - 斜率
b = 100 # b 是偏置，表示当房屋面积为 0 时的价格（虽然在实际中不太合理，但这是模型的一个参数）- 截距
x_i = 1.2
cost_1200sqft = w * x_i + b

# 格式化输出预测结果，表示房价大约为多少千美元
print(f"${cost_1200sqft:.0f} thousand dollars")

"""
重点知识点：
1. x_train 和 y_train 是线性回归最基本的输入与标签。
2. w*x + b 是线性模型的核心公式，w 控制斜率，b 控制偏移。
3. compute_model_output 用循环手工实现了模型预测的过程，是理解线性回归的好方法。
4. 画图习惯：真实点用散点，预测值用直线；对比观察模型是否合理。
"""