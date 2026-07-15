"""
基于 NumPy 的简单神经网络手写数字识别训练程序（MNIST）
只需运行: python mnist_train.py
"""

import numpy as np
import urllib.request
import gzip
import os

# ============================
# 1. 数据加载模块
# ============================

MNIST_URLS = {
    'train_images': 'http://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz',
    'train_labels': 'http://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz',
    'test_images':  'http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz',
    'test_labels':  'http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz',
}


def download_mnist(filename, url):
    """下载 MNIST 数据集到本地（仅首次需要）"""
    if os.path.exists(filename):
        print(f"[数据] 已存在: {filename}")
        return
    print(f"[数据] 正在下载: {url} ...")
    urllib.request.urlretrieve(url, filename)
    print(f"[数据] 下载完成: {filename}")


def load_mnist():
    """加载并返回 (训练图, 训练标签, 测试图, 测试标签)"""
    files = {}
    for key, url in MNIST_URLS.items():
        gz_name = key + '.gz'
        download_mnist(gz_name, url)
        files[key] = gz_name

    def _load_images(gz_path):
        with gzip.open(gz_path, 'rb') as f:
            # 前16字节: magic(4) + num(4) + rows(4) + cols(4)
            data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
        return data.reshape(-1, 784).astype(np.float32) / 255.0  # 归一化到 [0,1]

    def _load_labels(gz_path):
        with gzip.open(gz_path, 'rb') as f:
            data = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
        return data.astype(np.int64)

    x_train = _load_images(files['train_images'])
    y_train = _load_labels(files['train_labels'])
    x_test  = _load_images(files['test_images'])
    y_test  = _load_labels(files['test_labels'])

    return x_train, y_train, x_test, y_test


# ============================
# 2. 神经网络模型（纯 NumPy）
# ============================

class NeuralNetwork:
    """
    三层全连接神经网络:
    输入层(784) → 隐藏层(256) → 输出层(10)
    激活函数: ReLU + Softmax
    损失函数: 交叉熵
    """

    def __init__(self, input_size=784, hidden_size=256, output_size=10, lr=0.1):
        self.lr = lr

        # He 初始化权重
        self.W1 = np.random.randn(input_size, hidden_size).astype(np.float32) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros(hidden_size, dtype=np.float32)
        self.W2 = np.random.randn(hidden_size, output_size).astype(np.float32) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros(output_size, dtype=np.float32)

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(np.float32)

    def softmax(self, x):
        # 数值稳定性处理
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def forward(self, x):
        """前向传播，返回各层中间结果（用于反向传播）"""
        self.z1 = x @ self.W1 + self.b1       # (N, 256)
        self.a1 = self.relu(self.z1)          # (N, 256)
        self.z2 = self.a1 @ self.W2 + self.b2 # (N, 10)
        self.out = self.softmax(self.z2)      # (N, 10)
        return self.out

    def backward(self, x, y_true):
        """
        反向传播计算梯度
        x: (batch, 784)
        y_true: (batch,) 类别标签 0~9
        """
        batch_size = x.shape[0]

        # one-hot 编码
        y_onehot = np.zeros((batch_size, 10), dtype=np.float32)
        y_onehot[np.arange(batch_size), y_true] = 1

        # 输出层梯度 (Softmax + CrossEntropy 简化形式)
        dz2 = (self.out - y_onehot) / batch_size  # (N, 10)

        dW2 = self.a1.T @ dz2                     # (256, 10)
        db2 = np.sum(dz2, axis=0)                 # (10,)

        da1 = dz2 @ self.W2.T                     # (N, 256)
        dz1 = da1 * self.relu_derivative(self.z1) # (N, 256)

        dW1 = x.T @ dz1                           # (784, 256)
        db1 = np.sum(dz1, axis=0)                 # (256,)

        # 更新参数（梯度下降）
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def compute_loss(self, y_pred, y_true):
        """交叉熵损失"""
        batch_size = y_pred.shape[0]
        correct_logprobs = -np.log(y_pred[np.arange(batch_size), y_true] + 1e-8)
        return np.mean(correct_logprobs)

    def predict(self, x):
        """预测类别"""
        out = self.forward(x)
        return np.argmax(out, axis=1)

    def accuracy(self, x, y):
        """计算准确率"""
        preds = self.predict(x)
        return np.mean(preds == y)


# ============================
# 3. 训练流程
# ============================

def get_batch(x, y, batch_size):
    """随机采样一个 batch"""
    indices = np.random.choice(len(x), batch_size, replace=False)
    return x[indices], y[indices]


def train():
    print("=" * 50)
    print("手写数字识别训练程序 (MNIST + NumPy)")
    print("=" * 50)

    # 加载数据
    print("\n[1/4] 正在加载 MNIST 数据集...")
    x_train, y_train, x_test, y_test = load_mnist()
    print(f"      训练集: {x_train.shape}, 标签: {y_train.shape}")
    print(f"      测试集: {x_test.shape},  标签: {y_test.shape}")

    # 初始化模型
    print("\n[2/4] 初始化神经网络...")
    model = NeuralNetwork(input_size=784, hidden_size=256, output_size=10, lr=0.1)
    print("      网络结构: 784 → 256(ReLU) → 10(Softmax)")

    # 超参数
    epochs = 10
    batch_size = 128
    steps_per_epoch = len(x_train) // batch_size

    print("\n[3/4] 开始训练...")
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for step in range(steps_per_epoch):
            bx, by = get_batch(x_train, y_train, batch_size)
            out = model.forward(bx)
            loss = model.compute_loss(out, by)
            model.backward(bx, by)
            total_loss += loss

        avg_loss = total_loss / steps_per_epoch
        train_acc = model.accuracy(x_train[:5000], y_train[:5000])  # 取部分训练集评估
        test_acc = model.accuracy(x_test, y_test)
        print(f"  Epoch {epoch:02d}/{epochs}  平均损失: {avg_loss:.4f}  "
              f"训练准确率: {train_acc*100:.2f}%  测试准确率: {test_acc*100:.2f}%")

    # 最终评估
    print("\n[4/4] 训练完成！")
    final_test_acc = model.accuracy(x_test, y_test)
    print(f"      最终测试集准确率: {final_test_acc*100:.2f}%")
    print("=" * 50)

    # 演示：展示前 10 张测试图片的预测结果
    print("\n[演示] 前 10 张测试图片的预测 vs 真实标签:")
    sample_preds = model.predict(x_test[:10])
    print(f"      预测: {sample_preds}")
    print(f"      真实: {y_test[:10]}")


if __name__ == '__main__':
    train()