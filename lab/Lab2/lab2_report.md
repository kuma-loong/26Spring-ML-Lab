# 机器学习实验二报告

## 一、实验目的
1. 理解 BP 神经网络的前向传播、反向传播和梯度下降流程。
2. 掌握使用 PyTorch 完成 MNIST 手写数字分类的完整实验流程。
3. 学会在训练集、验证集、测试集三者分工明确的前提下进行模型调参。
4. 观察 `batch size`、网络深度、网络宽度、激活函数、Dropout 对模型效果的影响。
5. 在基础 MLP 之外，尝试联合调参、数据增强与 CNN 结构，并完成结果分析。

## 二、实验环境与工具
- 操作系统：macOS
- 芯片：Apple M5
- Python：3.12.13
- 深度学习框架：PyTorch 2.11.0
- TorchVision：0.26.0
- 主要库：`torch`、`torchvision`、`matplotlib`、`numpy`、`scikit-learn`
- 开发方式：`uv` 管理环境，Jupyter Notebook 执行
- 训练设备：`mps`

本实验优先使用 Apple Silicon 的 `mps` 后端；如果后端不可用或算子不支持，代码会自动回退到 CPU。此次完整运行实际使用设备为 `mps`。

## 三、实验内容与步骤

### 1. 任务一：环境搭建与基线运行

#### 1.1 数据集与预处理
- 数据集：MNIST
- 划分方式：`train=50000`、`val=10000`、`test=10000`
- 预处理：`ToTensor() + Normalize((0.1307,), (0.3081,))`

这里先补充一个基础知识：
- `ToTensor()` 把像素从 `0~255` 缩放到 `0~1`，让数值范围更适合神经网络。
- `Normalize()` 把数据进一步标准化到更稳定的分布，通常有助于加快收敛。
- 验证集的作用是调参，测试集的作用是最后一次客观评估，所以测试集不能反复使用，否则会把测试集“调熟”。

#### 1.2 基线模型设置

| 超参数 | 设置 |
| --- | --- |
| 网络结构 | `Flatten → Linear(784,128) → ReLU → Linear(128,10)` |
| batch size | 64 |
| 优化器 | `Adam(lr=0.001)` |
| 损失函数 | `CrossEntropyLoss()` |
| epoch | 5 |

#### 1.3 基线训练结果

基线最后 3 个 epoch：

| epoch | train_loss | train_acc | val_loss | val_acc | time(s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.0817 | 97.54% | 0.1169 | 96.50% | 4.86 |
| 4 | 0.0611 | 98.08% | 0.0940 | 97.16% | 4.85 |
| 5 | 0.0467 | 98.56% | 0.0882 | 97.34% | 4.83 |

训练曲线：

![Baseline Loss](artifacts/figures/baseline_loss_curve.png)
![Baseline Accuracy](artifacts/figures/baseline_accuracy_curve.png)

基线测试集结果：

| 指标 | 数值 |
| --- | ---: |
| test loss | 0.0818 |
| accuracy | 97.52% |
| precision (macro) | 0.9751 |
| recall (macro) | 0.9751 |
| f1-score (macro) | 0.9751 |

基线说明：
- 这个模型已经能够较稳定地完成 MNIST 分类，说明单隐藏层 MLP 足以学习大部分简单数字形状。
- 训练准确率高于验证准确率，说明模型已经开始对训练集更“熟”，但暂时没有明显失控过拟合。

### 2. 任务二：模型调参与对比实验

本部分始终遵守控制变量法：每次只改一个超参数，其他设置保持基线不变。

#### 2.1 不同 batch size

| 设置 | best epoch | best val_acc | best val_loss | total time(s) |
| --- | ---: | ---: | ---: | ---: |
| batch_size=32 | 5 | 97.03% | 0.1003 | 33.00 |
| batch_size=64 | 5 | 97.34% | 0.0882 | 24.19 |
| batch_size=128 | 5 | 96.95% | 0.0961 | 18.75 |

![Batch Size Compare](artifacts/figures/batch_size_compare.png)

分析：
- `batch_size=64` 验证集准确率最高。
- `32` 的更新更频繁，但时间更长，且验证效果没有超过 `64`。
- `128` 训练最快，但梯度更“平滑”，前 5 个 epoch 内收敛略慢，验证集效果稍弱。
- 这说明在本实验的 5 个 epoch 设置下，`64` 在“收敛速度”和“泛化表现”之间平衡最好。

#### 2.2 不同网络深度

| 设置 | best epoch | best val_acc | best val_loss | total time(s) |
| --- | ---: | ---: | ---: | ---: |
| 1 hidden layer | 5 | 97.34% | 0.0882 | 24.22 |
| 3 hidden layers | 4 | 97.11% | 0.0990 | 27.48 |
| 5 hidden layers | 4 | 96.79% | 0.1120 | 30.55 |

![Depth Compare](artifacts/figures/depth_compare.png)

分析：
- 更深不一定更好。这里 3 层和 5 层都没有超过 1 层。
- 原因是 MNIST 任务本身较简单，5 个 epoch 又比较短，更深的 MLP 参数更多、优化更难，在有限训练轮数下反而没有充分发挥。
- 从机器学习角度看，这体现了“模型复杂度”和“优化难度”之间的权衡。

#### 2.3 不同神经元数量（网络宽度）

| 设置 | best epoch | best val_acc | best val_loss | total time(s) |
| --- | ---: | ---: | ---: | ---: |
| hidden_dim=64 | 5 | 96.74% | 0.1113 | 24.33 |
| hidden_dim=128 | 5 | 97.34% | 0.0882 | 24.06 |
| hidden_dim=256 | 5 | 97.28% | 0.0882 | 27.04 |
| hidden_dim=512 | 3 | 97.51% | 0.0813 | 28.58 |

![Width Compare](artifacts/figures/width_compare.png)

分析：
- 宽度是主实验里影响最明显的一类单变量修改。
- `64` 太窄，容量不够，验证集性能明显偏低。
- `512` 在第 3 个 epoch 就达到 `97.51%`，说明更宽的隐藏层可以更快学习到更丰富的特征表示。
- 但 `512` 在第 4 个 epoch 验证集指标出现回落，说明模型容量更大后更容易过拟合，所以最后采用“保存验证集最佳 epoch”的策略而不是直接取最后一个 epoch。

#### 2.4 不同激活函数

| 设置 | best epoch | best val_acc | best val_loss | total time(s) |
| --- | ---: | ---: | ---: | ---: |
| relu | 5 | 97.34% | 0.0882 | 25.85 |
| leaky_relu | 5 | 97.29% | 0.0940 | 26.37 |
| tanh | 5 | 96.44% | 0.1126 | 25.10 |
| sigmoid | 5 | 96.19% | 0.1261 | 25.63 |

![Activation Compare](artifacts/figures/activation_compare.png)

分析：
- `ReLU` 最好，`LeakyReLU` 与其非常接近。
- `Sigmoid` 和 `Tanh` 效果较弱，原因之一是它们更容易在较大输入下进入饱和区，导致梯度变小，训练速度下降。
- 对初学者来说，这一组实验很典型地体现了“激活函数影响梯度传播效率”。

#### 2.5 Dropout 对比

| 设置 | best epoch | best val_acc | best val_loss | total time(s) |
| --- | ---: | ---: | ---: | ---: |
| dropout_p=0.0 | 5 | 97.34% | 0.0882 | 28.77 |
| dropout_p=0.2 | 4 | 97.18% | 0.0958 | 24.84 |
| dropout_p=0.5 | 5 | 96.55% | 0.1168 | 13.78 |

![Dropout Compare](artifacts/figures/dropout_compare.png)

分析：
- 本实验中不加 Dropout 最好。
- `p=0.2` 的训练准确率明显低于无 Dropout，但验证集并没有更好，说明当前基线模型并没有强烈过拟合到必须依赖 Dropout 抑制。
- `p=0.5` 正则过强，训练与验证都偏低，出现了更明显的欠拟合。
- 这说明正则化不是越强越好，它必须匹配模型复杂度和数据难度。

#### 2.6 不同调参方向的最佳单变量结果对比

| 调参方向 | 最佳设置 | best epoch | best val_acc | best val_loss |
| --- | --- | ---: | ---: | ---: |
| batch size | `batch_size=64` | 5 | 97.34% | 0.0882 |
| depth | `1 hidden layer` | 5 | 97.34% | 0.0882 |
| width | `hidden_dim=512` | 3 | 97.51% | 0.0813 |
| activation | `relu` | 5 | 97.34% | 0.0882 |
| dropout | `dropout_p=0.0` | 5 | 97.34% | 0.0882 |

![Best Single Compare](artifacts/figures/best_single_compare.png)

结论：
- 单变量最佳结果来自“网络宽度”方向，即 `hidden_dim=512`。
- 这意味着在本次实验设置下，模型容量不足比优化器、激活函数、Dropout 更容易成为瓶颈。

#### 2.7 思考题回答

**a) 不同调参方向中，哪一类改动对模型性能影响最明显？**

网络宽度最明显。`hidden_dim=64` 到 `hidden_dim=512` 的 best `val_acc` 从 `96.74%` 提升到 `97.51%`，差值达到 `0.77%`。相比之下，`batch size` 最好和最差只差 `0.39%`，激活函数最好和最差差 `1.15%` 但其中 `sigmoid/tanh` 更像是明显不适合当前任务的设置；综合“提升效果”和“可持续性”看，宽度提升最直接。

**b) 收敛速度更快的模型，最终验证效果是否一定更好？**

不一定。`hidden_dim=512` 在第 3 个 epoch 就达到 `97.51%`，收敛确实更快；但联合调参里 `bs=128 | hd=[256] | act=relu | drop=0.0` 在早期也很快，却最终没有超过它。更典型的是 CNN：它不仅收敛快，而且最终也更好，但这是因为模型结构更适合图像，而不是单纯因为“快”。所以“收敛快”只是一个信号，不是充分条件。

**c) 训练集准确率更高，是否一定代表模型泛化能力更强？**

不一定。`hidden_dim=512` 在第 5 个 epoch 的 `train_acc=98.86%`，但最佳验证结果出现在第 3 个 epoch；第 4 个 epoch 反而掉到 `96.76%`。这说明训练准确率继续提高时，验证集不一定同步提升，模型可能开始记忆训练集细节。泛化能力应优先看验证集和测试集，而不是只看训练集。

### 3. 最终模型选择前的主实验候选

主实验内最强的 MLP 候选是：
- `batch_size=64`
- `hidden_dims=[512]`
- `activation=relu`
- `dropout=0.0`

其重训练后的最佳验证结果为：

| 指标 | 数值 |
| --- | ---: |
| best epoch | 3 |
| best val_acc | 97.51% |
| best val_loss | 0.0813 |

## 四、附加题（选做）

### 1. 联合调参探索

搜索空间：
- `batch_size ∈ {64, 128}`
- `hidden_dims ∈ {[256], [128,128,128]}`
- `activation ∈ {relu, leaky_relu}`
- `dropout_p ∈ {0.0, 0.2}`

最优联合调参结果：

| 最优配置 | best epoch | best val_acc | best val_loss |
| --- | ---: | ---: | ---: |
| `bs=64, hidden_dims=[256], activation=leaky_relu, dropout=0.0` | 5 | 97.41% | 0.0861 |

![Joint Tuning Top4](artifacts/figures/joint_tuning_top4.png)

分析：
- 联合调参最优结果没有超过 `hidden_dim=512` 的单变量最优 MLP。
- 这说明“把每个方向看起来不错的参数简单拼起来”不一定最优，参数之间存在耦合。
- 例如更深的网络可能需要更多 epoch、更细的学习率或不同正则强度，不能直接照搬基线训练预算。

### 2. 数据增强

增强策略：
- 只对训练集使用 `RandomRotation(15)` 和 `RandomCrop(28, padding=2)`
- 验证集和测试集继续使用普通标准化变换

增强前后对比：

| 模型 | best val_acc | best val_loss |
| --- | ---: | ---: |
| candidate MLP | 97.51% | 0.0813 |
| augmented MLP | 97.61% | 0.0790 |

![Augmentation Compare](artifacts/figures/augmentation_compare.png)

分析：
- 数据增强后训练准确率下降到了 `95.90%`，但验证准确率上升到 `97.61%`。
- 这正是数据增强的典型效果：训练样本变“更难”，模型不容易死记硬背，泛化能力反而更强。
- 从机器学习角度看，数据增强本质上是在扩大训练分布，让模型学习更稳定的判别特征。

### 3. 自定义网络结构：CNN

CNN 结构：
- `Conv2d(1,32,3,padding=1) + BatchNorm2d + ReLU + MaxPool2d`
- `Conv2d(32,64,3,padding=1) + BatchNorm2d + ReLU + MaxPool2d`
- `Flatten + Linear(64*7*7,128) + ReLU + Dropout(0.25) + Linear(128,10)`

CNN 与基线、最佳 MLP 的对比：

| 模型 | best val_acc | best val_loss | total time(s) |
| --- | ---: | ---: | ---: |
| baseline MLP | 97.34% | 0.0882 | 27.07 |
| candidate MLP | 97.51% | 0.0813 | 14.95 |
| CNN | 98.80% | 0.0368 | 21.87 |

![CNN Compare](artifacts/figures/cnn_compare.png)

分析：
- CNN 显著优于 MLP，因为卷积层能够利用图像的局部空间结构。
- 对 MNIST 这种二维图像，卷积核会学习边缘、笔画、局部形状，再通过池化逐步聚合成更高层语义。
- MLP 先 `Flatten` 再全连接，会丢失空间邻接关系，因此在图像任务上通常不如 CNN。

## 五、最终模型选择与测试

最终候选比较：

| 模型 | best val_acc | best val_loss |
| --- | ---: | ---: |
| candidate MLP | 97.51% | 0.0813 |
| joint tuned MLP | 97.41% | 0.0861 |
| augmented MLP | 97.61% | 0.0790 |
| CNN | 98.80% | 0.0368 |

![Final Candidate Compare](artifacts/figures/final_candidate_compare.png)

按“`val_acc` 优先、`val_loss` 次优”的规则，最终选定模型为 `CNN`。

最终测试集结果：

| 指标 | 数值 |
| --- | ---: |
| test loss | 0.0313 |
| accuracy | 99.04% |
| precision (macro) | 0.9903 |
| recall (macro) | 0.9904 |
| f1-score (macro) | 0.9903 |

和基线模型相比：
- 测试准确率从 `97.52%` 提升到 `99.04%`
- test loss 从 `0.0818` 降到 `0.0313`

这说明 CNN 在 MNIST 上具有明显结构优势。

## 六、实验总结与心得

本次实验让我把“训练集负责学习、验证集负责选模型、测试集负责最终评估”这条机器学习实验规范真正跑通了一遍。最直观的体会有三点：

1. 调参不能只看训练集准确率，必须结合验证集曲线判断是否过拟合。
2. 模型更深不一定更好，参数更多也不一定一定赢，训练预算和模型复杂度需要匹配。
3. 对图像任务而言，结构设计往往比单纯调 MLP 超参数更重要，CNN 能利用局部空间信息，所以提升非常明显。

这次实验中还学到了两个很实用的工程细节：
- 训练时保存验证集最佳 epoch 的参数，比直接取最后一个 epoch 更稳妥。
- Apple Silicon 上使用 `mps` 可以显著加快实验迭代，对课程实验非常友好。

附：本次完整运行生成的摘要文件为 [lab2_summary.json](artifacts/lab2_summary.json)。
