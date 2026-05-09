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

下表统一展示各设置在“最佳验证 epoch”对应的 `train_loss / train_acc / val_loss / val_acc / time(s)`。

| 设置 | epoch | train_loss | train_acc | val_loss | val_acc | time(s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| batch_size=32 | 5 | 0.0458 | 98.44% | 0.1003 | 97.03% | 6.58 |
| batch_size=64 | 5 | 0.0467 | 98.56% | 0.0882 | 97.34% | 4.83 |
| batch_size=128 | 5 | 0.0592 | 98.25% | 0.0961 | 96.95% | 3.68 |

![Batch Size Compare](artifacts/figures/batch_size_compare.png)

分析：
- 从统一指标表看，`batch_size=64` 的 `val_acc=97.34%` 最高、`val_loss=0.0882` 最低，是这组三者里最优的；`32` 为 `97.03% / 0.1003`，`128` 为 `96.95% / 0.0961`。这说明在本实验的训练预算下，过小或过大的 batch 都不是最优点。
- 从训练过程看，`batch_size=32` 在每个 epoch 内参数更新次数更多，所以前几轮 `train_loss` 降得很快，但每轮耗时达到约 `6.6s`，总耗时 `33.00s`，明显高于 `64` 和 `128`。这属于“小 batch 梯度噪声更大、更新更细碎”的典型现象。
- `batch_size=128` 的总耗时最短，仅 `18.75s`，但它在第 1 个 epoch 的 `val_acc=94.41%`，明显低于 `32` 的 `95.60%` 和 `64` 的 `95.27%`，说明大 batch 在前期学习上更稳但不够灵活，有限 epoch 内不容易迅速靠近更优区域。
- `batch_size=64` 的表现最均衡：既没有 `32` 那样过高的时间成本，也没有 `128` 那样偏慢的前期收敛。它在最佳 epoch 时的 `train_loss=0.0467`、`train_acc=98.56%` 与验证指标搭配得较协调，说明这个 batch 大小在梯度方差和估计稳定性之间取得了较好的折中。
- 背后的原因可以从梯度估计理解：batch 太小，单次梯度受样本波动影响更大，优化路径更“抖”；batch 太大，梯度估计虽更稳定，但探索能力下降，在固定 epoch 下容易显得“走得稳但走得慢”。

#### 2.2 不同网络深度

| 设置 | epoch | train_loss | train_acc | val_loss | val_acc | time(s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 hidden layer | 5 | 0.0467 | 98.56% | 0.0882 | 97.34% | 4.82 |
| 3 hidden layers | 4 | 0.0656 | 97.89% | 0.0990 | 97.11% | 5.43 |
| 5 hidden layers | 4 | 0.0809 | 97.54% | 0.1120 | 96.79% | 6.15 |

![Depth Compare](artifacts/figures/depth_compare.png)

分析：
- 更深不一定更好，这一组结果很典型。`1 hidden layer` 的 `val_acc=97.34%` 最高、`val_loss=0.0882` 最低，优于 `3 hidden layers` 的 `97.11% / 0.0990` 和 `5 hidden layers` 的 `96.79% / 0.1120`。
- 从前期收敛看，深层网络并没有展现出优势。`5 hidden layers` 在第 1 个 epoch 只有 `94.32%` 的验证准确率，而单层模型已达到 `95.27%`；说明在相同优化器和学习率下，更深的 MLP 更难在早期快速优化到合适区域。
- `3 hidden layers` 和 `5 hidden layers` 都在第 4 个 epoch 达到各自最佳，然后第 5 个 epoch 验证指标停止提升甚至略回落，例如 `3 hidden layers` 从 `97.11%` 掉到 `97.01%`，`5 hidden layers` 从 `96.79%` 掉到 `96.68%`。这说明更深网络在当前数据和训练轮数下开始出现“训练还能继续压低 loss，但验证集收益不足”的现象。
- 从训练端看，深度增加后最佳 epoch 对应的 `train_loss` 反而从 `0.0467` 上升到 `0.0656`、`0.0809`，`train_acc` 也从 `98.56%` 下降到 `97.89%`、`97.54%`，说明更深网络在当前预算下连训练集都没有优化得更好。与此同时单 epoch 时间从 `4.82s` 增加到 `6.15s`，代价更高。
- 背后的原因可以理解为：任务复杂度不足以支撑更深网络的优势，而训练预算又不足以把更深模型完全训好，因此“模型容量增加”带来的好处，被“优化更难、收敛更慢”的代价抵消了。

#### 2.3 不同神经元数量（网络宽度）

| 设置 | epoch | train_loss | train_acc | val_loss | val_acc | time(s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hidden_dim=64 | 5 | 0.0706 | 97.91% | 0.1113 | 96.74% | 4.84 |
| hidden_dim=128 | 5 | 0.0467 | 98.56% | 0.0882 | 97.34% | 4.81 |
| hidden_dim=256 | 5 | 0.0376 | 98.78% | 0.0882 | 97.28% | 5.07 |
| hidden_dim=512 | 3 | 0.0585 | 98.07% | 0.0813 | 97.51% | 5.94 |

![Width Compare](artifacts/figures/width_compare.png)

分析：
- 宽度是主实验中最有效的一类调参。`hidden_dim=64` 到 `hidden_dim=512` 的 `val_acc` 从 `96.74%` 提升到 `97.51%`，`val_loss` 从 `0.1113` 降到 `0.0813`，提升幅度比 batch size 或 depth 的改动更直接。
- `hidden_dim=64` 的现象很明显：训练和验证都偏低，第 5 个 epoch 的 `train_acc=97.91%`，低于 `128` 的 `98.56%` 和 `512` 的 `98.86%`。这说明网络太窄，隐藏层能表示的特征有限，模型存在一定欠拟合。
- `hidden_dim=128` 和 `hidden_dim=256` 的差距不大：虽然 `256` 的 `train_loss=0.0376`、`train_acc=98.78%` 更强，说明它在训练集上拟合更充分，但两者 `val_loss` 都是 `0.0882`，且 `val_acc` 反而 `128` 略高，说明训练更强并没有自动转化成更好的泛化。
- `hidden_dim=512` 最值得分析。它在第 1 个 epoch 就达到 `96.29%`，高于 `64` 的 `94.17%`、`128` 的 `95.27%`、`256` 的 `95.84%`；第 3 个 epoch 达到最佳 `97.51%`，说明更宽的隐藏层确实提升了特征表达能力和早期学习效率。
- 但 `512` 也出现了更强的过拟合迹象：第 3 个 epoch 的 `val_loss=0.0813` 最优，到第 4 个 epoch 却反弹到 `0.1009`，`val_acc` 也从 `97.51%` 掉到 `96.76%`。与此同时训练准确率仍在继续上升，这正是“大容量模型先更强、后更容易记忆训练集噪声”的典型表现。
- 从原因上看，宽度增加会让每层能同时保留更多判别特征，对 MNIST 这种低分辨率图像任务很有效；但参数一多，模型就更容易把训练集局部细节也学进去，所以必须依赖验证集选最佳 epoch，而不能机械地取最后一个 epoch。

#### 2.4 不同激活函数

| 设置 | epoch | train_loss | train_acc | val_loss | val_acc | time(s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| relu | 5 | 0.0467 | 98.56% | 0.0882 | 97.34% | 5.79 |
| leaky_relu | 5 | 0.0485 | 98.50% | 0.0940 | 97.29% | 5.63 |
| tanh | 5 | 0.0589 | 98.39% | 0.1126 | 96.44% | 5.03 |
| sigmoid | 5 | 0.0907 | 97.52% | 0.1261 | 96.19% | 5.07 |

![Activation Compare](artifacts/figures/activation_compare.png)

分析：
- `ReLU` 最好，`val_acc=97.34%`、`val_loss=0.0882` 都优于其他激活；`LeakyReLU` 非常接近，为 `97.29% / 0.0940`。两者差距很小，说明在这类简单图像分类任务中，分段线性激活都能保持较好的梯度传播。
- `Sigmoid` 和 `Tanh` 的差距就更明显了。`Sigmoid` 的 `train_loss=0.0907`、`train_acc=97.52%`、`val_loss=0.1261`、`val_acc=96.19%` 都落后；`Tanh` 略好，但也只有 `96.44%`。这说明它们在当前网络与学习率设置下收敛明显慢于 ReLU 系。
- 从 epoch 过程看，`Sigmoid` 第 1 个 epoch 的 `val_acc=92.68%`，远低于 `ReLU` 的 `95.27%`；直到第 5 个 epoch 也没追上。这不是偶然波动，而是优化动力不足的持续体现。
- `Tanh` 的表现介于两者之间，说明它虽然零中心、通常比 `Sigmoid` 更容易训练，但依然会受到饱和区影响；而 `ReLU` 在正区间梯度恒定，能更有效地把误差信号传回前层。
- `LeakyReLU` 理论上可以缓解“神经元死亡”问题，但本实验里普通 `ReLU` 已经足够稳定，所以 `LeakyReLU` 没体现出明显优势，只是验证损失略高于 `ReLU`。
- 这组实验背后的核心原因是：激活函数不仅决定非线性能力，也决定梯度如何传播。对浅层 MLP 和标准化后的 MNIST，`ReLU` 既简单又高效，因此成为最合适的选择。

#### 2.5 Dropout 对比

| 设置 | epoch | train_loss | train_acc | val_loss | val_acc | time(s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dropout_p=0.0 | 5 | 0.0467 | 98.56% | 0.0882 | 97.34% | 5.35 |
| dropout_p=0.2 | 4 | 0.0965 | 97.01% | 0.0958 | 97.18% | 5.54 |
| dropout_p=0.5 | 5 | 0.1647 | 94.90% | 0.1168 | 96.55% | 2.68 |

![Dropout Compare](artifacts/figures/dropout_compare.png)

分析：
- 本实验中不加 Dropout 最好，`dropout_p=0.0` 的 `val_acc=97.34%` 最高、`val_loss=0.0882` 最低，优于 `p=0.2` 的 `97.18% / 0.0958` 和 `p=0.5` 的 `96.55% / 0.1168`。
- 先看训练端差异：随着 Dropout 增大，最佳 epoch 对应的 `train_loss` 从 `0.0467` 升到 `0.0965`、`0.1647`，`train_acc` 从 `98.56%` 降到 `97.01%`、`94.90%`。这说明 Dropout 的确在强制模型不要过度依赖某些局部特征。
- 再看验证端，`p=0.2` 虽然缩小了 train-val 间隙，但验证准确率并没有超过无 Dropout，说明当前基线模型并没有严重到需要额外随机失活来纠正的过拟合。
- `p=0.5` 的现象最明显：无论训练还是验证都偏低，且 5 个 epoch 内提升速度也更慢，说明正则化过强后，大量特征在训练时被随机屏蔽，模型有效容量下降过多，已经从“防过拟合”变成了“抑制学习”。
- 这里可以看到一个很重要的实验现象：并不是 train-val 间隔更小就一定更好。如果间隔变小是因为训练能力本身被削弱，那么它反映的不是泛化增强，而是欠拟合加重。
- 背后的原因是 Dropout 本质上是一种随机正则化，它更适合模型过大、训练样本不足或明显过拟合的情形。当前基线 MLP 规模并不算大，MNIST 也比较规范，所以额外加较强 Dropout 反而破坏了原本已经较好的拟合能力。

#### 2.6 不同调参方向的最佳单变量结果对比

| 调参方向 | 最佳设置 | epoch | train_loss | train_acc | val_loss | val_acc | time(s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| batch size | `batch_size=64` | 5 | 0.0467 | 98.56% | 0.0882 | 97.34% | 4.83 |
| depth | `1 hidden layer` | 5 | 0.0467 | 98.56% | 0.0882 | 97.34% | 4.82 |
| width | `hidden_dim=512` | 3 | 0.0585 | 98.07% | 0.0813 | 97.51% | 5.94 |
| activation | `relu` | 5 | 0.0467 | 98.56% | 0.0882 | 97.34% | 5.79 |
| dropout | `dropout_p=0.0` | 5 | 0.0467 | 98.56% | 0.0882 | 97.34% | 5.35 |

![Best Single Compare](artifacts/figures/best_single_compare.png)

结论：
- 这张图中部分曲线会重合，因为 `batch_size=64`、`1 hidden layer`、`relu`、`dropout_p=0.0` 这 4 组最优单变量设置都回到了基线参数，因此它们对应的训练与验证轨迹完全一致。
- 单变量最佳结果来自“网络宽度”方向，即 `hidden_dim=512`。
- 从统一指标表也能看出，`hidden_dim=512` 虽然 `train_loss` 不是最低、`time(s)` 也不是最短，但它的 `val_acc=97.51%` 最高、`val_loss=0.0813` 最低，说明在模型选择阶段，验证集指标比单纯训练更充分或训练更快更值得优先参考。

#### 2.7 思考题回答

**a) 不同调参方向中，哪一类改动对模型性能影响最明显？**

网络宽度最明显。`hidden_dim=64` 到 `hidden_dim=512` 的 best `val_acc` 从 `96.74%` 提升到 `97.51%`，差值达到 `0.77%`。相比之下，`batch size` 最好和最差只差 `0.39%`，激活函数最好和最差差 `1.15%` 但其中 `sigmoid/tanh` 更像是明显不适合当前任务的设置；综合“提升效果”和“可持续性”看，宽度提升最直接。

**b) 收敛速度更快的模型，最终验证效果是否一定更好？**

不一定。`hidden_dim=512` 在第 3 个 epoch 就达到 `97.51%`，收敛确实更快；但联合调参里 `bs=128 | hd=[256] | act=relu | drop=0.0` 在早期也很快，却最终没有超过它。更典型的是 CNN：它不仅收敛快，而且最终也更好，但这是因为模型结构更适合图像，而不是单纯因为“快”。所以“收敛快”只是一个信号，不是充分条件。

**c) 训练集准确率更高，是否一定代表模型泛化能力更强？**

不一定。`hidden_dim=512` 在第 5 个 epoch 的 `train_acc=98.86%`，但最佳验证结果出现在第 3 个 epoch；第 4 个 epoch 反而掉到 `96.76%`。这说明训练准确率继续提高时，验证集不一定同步提升，模型可能开始记忆训练集细节。泛化能力应优先看验证集和测试集，而不是只看训练集。

#### 2.8 调参实验最优结果的测试集评估

按照任务二的要求，在完成单变量调参与对比实验后，选择主实验内验证集表现最好的参数配置，在测试集上做一次最终评估。这里选择的配置为：

- `batch_size=64`
- `hidden_dims=[512]`
- `activation=relu`
- `dropout=0.0`

补跑测试结果如下：

| 模型 | best epoch | test_loss | test_acc | precision (macro) | recall (macro) | f1-score (macro) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tuned MLP | 3 | 0.0684 | 97.86% | 0.9788 | 0.9784 | 0.9785 |

分析：
- 这次测试准确率达到 `97.86%`，高于基线模型的 `97.52%`，说明调参后的最佳 MLP 确实带来了有效提升。
- 同时 `test_loss=0.0684` 也低于基线的 `0.0818`，说明模型在测试集上的预测不仅更准，而且整体输出更稳定。
- 这个结果可以作为“主实验调参完成后的正式测试成绩”，和后面附加题中的 CNN 最终成绩区分开来。前者回答的是“只靠 MLP 调参能做到什么程度”，后者回答的是“加入更合适的网络结构后还能提升多少”。

### 3. 最终模型选择前的主实验候选

主实验内最强的 MLP 候选是：
- `batch_size=64`
- `hidden_dims=[512]`
- `activation=relu`
- `dropout=0.0`

其重训练后的最佳验证结果为：

| 模型 | epoch | train_loss | train_acc | val_loss | val_acc | time(s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| candidate MLP | 3 | 0.0585 | 98.07% | 0.0813 | 97.51% | 2.88 |

分析：
- 这个候选模型来自“最佳单变量宽度”方向，因此它最核心的优势仍然体现在验证端：`val_acc=97.51%` 是主实验 MLP 中最高，`val_loss=0.0813` 也是最低。
- 需要注意的是，它在最佳 epoch 时的 `train_loss=0.0585` 并不是所有 MLP 里最低，`train_acc=98.07%` 也不是最高，但这并不妨碍它成为更好的候选。原因是模型选择应优先看验证集而不是训练集。
- 这再次说明：训练端更强，只代表模型更会拟合训练样本；真正决定泛化优劣的仍然是验证集表现。

## 四、附加题（选做）

### 1. 联合调参探索

搜索空间：
- `batch_size ∈ {64, 128}`
- `hidden_dims ∈ {[256], [128,128,128]}`
- `activation ∈ {relu, leaky_relu}`
- `dropout_p ∈ {0.0, 0.2}`

实现思路：
- 单变量实验只能回答“某一个参数单独变化时会发生什么”，但真实模型效果往往由多个参数共同决定。
- 因此这里在单变量实验的基础上，选取几个表现较好的候选值组成一个紧凑搜索网格，再用统一的 `run_experiment(...)` 逐组训练。
- 为了保证公平，所有组合保持相同的优化器、学习率和训练轮数，仍然按验证集 `val_acc` 优先、`val_loss` 次优选择最优组合。

关键代码片段：

```python
joint_search_configs = {}
for batch_size_value in [64, 128]:
    for hidden_dims_value in [[256], [128, 128, 128]]:
        for activation_value in ["relu", "leaky_relu"]:
            for dropout_value in [0.0, 0.2]:
                name = (
                    f"bs={batch_size_value} | hd={hidden_dims_value} | "
                    f"act={activation_value} | drop={dropout_value}"
                )
                joint_search_configs[name] = dict(
                    batch_size=batch_size_value,
                    hidden_dims=hidden_dims_value,
                    activation_name=activation_value,
                    dropout_p=dropout_value,
                )
```

最优联合调参结果：

| 最优配置 | epoch | train_loss | train_acc | val_loss | val_acc | time(s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bs=64, hidden_dims=[256], activation=leaky_relu, dropout=0.0` | 5 | 0.0386 | 98.74% | 0.0879 | 97.49% | 2.82 |

![Joint Tuning Top4](artifacts/figures/joint_tuning_top4.png)

分析：
- 联合调参最优结果的训练端非常强，`train_loss=0.0386`、`train_acc=98.74%` 都优于不少单变量 MLP，说明组合参数确实提升了拟合训练集的能力。
- 但它的验证端 `val_acc=97.49%`、`val_loss=0.0879` 仍然没有超过单变量最佳的 `hidden_dim=512`。这说明“训练更好”并不自动等于“泛化更好”。
- 从时间上看，这个配置单 epoch 约 `2.82s`，比很多单变量实验都更快，说明 `batch_size=64 + hidden_dim=256` 这组组合在计算效率上并不差。
- 真正限制它的不是训练速度，而是参数之间的耦合效应：`leaky_relu` 和 `hidden_dim=256` 的组合虽然稳定，但没有把特征表达能力推到 `hidden_dim=512` 那样强，因此验证集收益仍略低。
- 这说明“把几个看起来不错的超参数拼起来”不一定最优，联合调参本质上是重新搜索一个新的最优点，而不是简单叠加单变量结论。

### 2. 数据增强

增强策略：
- 只对训练集使用 `RandomRotation(15)` 和 `RandomCrop(28, padding=2)`
- 验证集和测试集继续使用普通标准化变换

实现思路：
- 数据增强的目标不是让训练集更容易，而是主动制造更复杂、更接近真实扰动的输入，让模型学到“旋转后、轻微平移后仍然是同一个数字”的不变性。
- 这里严格区分训练、验证、测试三类数据：只有训练集使用随机增强；验证集和测试集保持固定预处理，以免评价结果被随机因素污染。
- 为了对比增强前后的差异，我保持模型结构不变，只替换训练集变换，这样观察到的效果可以主要归因于数据增强本身。

关键代码片段：

```python
train_aug_transform = transforms.Compose([
    transforms.RandomRotation(15),
    transforms.RandomCrop(28, padding=2),
    transforms.ToTensor(),
    transforms.Normalize(MNIST_MEAN, MNIST_STD),
])

train_full_aug = datasets.MNIST("./data", train=True, download=True, transform=train_aug_transform)
train_dataset_aug = Subset(train_full_aug, train_indices)
```

增强前后对比：

| 模型 | epoch | train_loss | train_acc | val_loss | val_acc | time(s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| candidate MLP | 3 | 0.0585 | 98.07% | 0.0813 | 97.51% | 2.88 |
| augmented MLP | 5 | 0.1315 | 95.90% | 0.0790 | 97.61% | 4.09 |

![Augmentation Compare](artifacts/figures/augmentation_compare.png)

分析：
- 数据增强后，训练端明显变难：`train_loss` 从 `0.0585` 上升到 `0.1315`，`train_acc` 从 `98.07%` 降到 `95.90%`。这说明增强后的训练样本不再像原始样本那样容易被模型快速记住。
- 但验证端反而变好：`val_acc` 从 `97.51%` 升到 `97.61%`，`val_loss` 从 `0.0813` 降到 `0.0790`。这正是数据增强最典型的现象，即“训练更难，但泛化更强”。
- 单 epoch 时间也从 `2.88s` 增加到 `4.09s`，说明随机旋转和随机裁剪带来了额外计算开销。不过这部分代价换来了更稳健的验证表现，是值得的。
- 背后的原因是：数据增强相当于主动制造输入扰动，让模型学习“数字在轻微旋转、平移后仍然属于同一类”的不变性，因此减少了对训练集中固定像素布局的依赖。

### 3. 自定义网络结构：CNN

CNN 结构：
- `Conv2d(1,32,3,padding=1) + BatchNorm2d + ReLU + MaxPool2d`
- `Conv2d(32,64,3,padding=1) + BatchNorm2d + ReLU + MaxPool2d`
- `Flatten + Linear(64*7*7,128) + ReLU + Dropout(0.25) + Linear(128,10)`

实现思路：
- 基础 MLP 先把图片拉平成 784 维向量，再做全连接分类，这种方式无法显式利用像素之间的空间邻接关系。
- 因此这里改用 CNN：先用卷积层提取局部纹理和笔画特征，再用池化压缩空间尺寸，最后通过全连接层完成分类。
- `BatchNorm2d` 用来稳定训练过程，`Dropout(0.25)` 用来抑制后端分类头过拟合，这样既保留卷积特征提取能力，也兼顾训练稳定性。

关键代码片段：

```python
def build_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 128),
        nn.ReLU(),
        nn.Dropout(0.25),
        nn.Linear(128, 10),
    )
```

CNN 与基线、最佳 MLP 的对比：

| 模型 | epoch | train_loss | train_acc | val_loss | val_acc | time(s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline MLP | 5 | 0.0467 | 98.56% | 0.0882 | 97.34% | 4.83 |
| candidate MLP | 3 | 0.0585 | 98.07% | 0.0813 | 97.51% | 2.88 |
| CNN | 5 | 0.0324 | 98.94% | 0.0368 | 98.80% | 3.88 |

![CNN Compare](artifacts/figures/cnn_compare.png)

分析：
- 从统一指标表看，CNN 在训练端和验证端都明显占优：`train_loss=0.0324` 最低、`train_acc=98.94%` 最高、`val_loss=0.0368` 最低、`val_acc=98.80%` 最高。
- 候选 MLP 虽然比 baseline MLP 更好，但两者的验证准确率仍停留在 `97%` 档，而 CNN 直接提升到接近 `99%`。这不是简单调参能带来的微调收益，而是模型结构变化带来的跃迁。
- 单 epoch 时间上，CNN 的 `3.88s` 虽然高于 candidate MLP 的 `2.88s`，但并没有高很多；换来的却是 `1.29%` 的验证准确率提升和大幅下降的验证损失，性价比非常高。
- 原因在于卷积层能利用图像局部空间结构。对 MNIST 这种二维灰度图，卷积核会先学习边缘、拐角、笔画等局部模式，再通过池化逐步聚合成更稳定的高层特征；而 MLP 在 `Flatten` 后把二维结构打散，只能把每个像素当独立输入处理，因此天然吃亏。

## 五、最终模型选择与测试

最终候选比较：

| 模型 | epoch | train_loss | train_acc | val_loss | val_acc | time(s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| candidate MLP | 3 | 0.0585 | 98.07% | 0.0813 | 97.51% | 2.88 |
| joint tuned MLP | 5 | 0.0386 | 98.74% | 0.0879 | 97.49% | 2.82 |
| augmented MLP | 5 | 0.1315 | 95.90% | 0.0790 | 97.61% | 4.09 |
| CNN | 5 | 0.0324 | 98.94% | 0.0368 | 98.80% | 3.88 |

![Final Candidate Compare](artifacts/figures/final_candidate_compare.png)

按“`val_acc` 优先、`val_loss` 次优”的规则，最终选定模型为 `CNN`。

分析：
- `joint tuned MLP` 的训练端很强，`train_loss=0.0386`、`train_acc=98.74%` 甚至优于 `candidate MLP`，但它的 `val_acc=97.49%` 反而略低，说明更强的训练拟合并没有带来更强的泛化。
- `augmented MLP` 的训练端最弱，`train_acc` 只有 `95.90%`，但验证端优于两个普通 MLP，说明数据增强确实改善了泛化能力。
- `CNN` 则同时在训练端和验证端都最强：它不仅 `val_acc=98.80%` 最高，而且 `val_loss=0.0368` 远低于其他候选，说明它不仅分类更准，而且输出置信度也更稳定。
- 因此最终选择 CNN 是很自然的：如果只看训练指标，可能会误以为 `joint tuned MLP` 已经足够强；但一旦把验证集指标纳入统一比较，就能清楚看到 CNN 的全面优势。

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
