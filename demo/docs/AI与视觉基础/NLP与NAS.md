# 2.5 NLP 与 NAS

自然语言处理与大语言模型是 VLA 范式的重要组成部分；神经网络结构搜索（NAS）用于自动寻找满足算力与精度约束的网络结构。

## 🔑 本节要点

- NLP / 大语言模型是 VLA 范式的基础：视觉编码器提取环境表示，语言模型负责推理与指令理解，动作头输出控制。
- BERT 通过掩码语言模型（MLM）与连续语句判断（NSP）进行预训练，再迁移到下游任务。
- NAS 在搜索空间、搜索策略与评估指标间权衡，在车端部署中用于平衡算力、延迟与精度。

> 💡 本篇以概念梳理为主，可结合 [2.4 Transformer](/AI与视觉基础/Transformer) 的自注意力演示理解模型基础。


## 📖 详细内容

### 2.5.1 NLP 自然语言处理

#### 一、简介

seq2seq(Sequence to Sequence)是一种输入不定长序列，产生不定长序列的模型，典型的处理任务是机器翻译，输入一段不定长的源语言文字（如中文），而产生一段不定长的目标语言文字（如英文）。

<p align="center"><img src="/legacy/AI%E4%B8%8E%E8%A7%86%E8%A7%89%E5%9F%BA%E7%A1%80/imgs/seq2seq.svg" width="760" height="333"></p>

seq2seq模型通常会选用编码器解码器（Encoder-Decoder）架构，编码器接受不定长输入并产生一定大小的上下文（Context），再将上下文投喂给解码器，产生不定长的输出。

<p align="center"><img src="/legacy/AI%E4%B8%8E%E8%A7%86%E8%A7%89%E5%9F%BA%E7%A1%80/imgs/encoder-decoder.svg" width="760" height="328"></p>

在机器翻译的情况下，上下文是一个向量（通常是一个数字数组）。编码器和解码器往往都是递归神经网络RNN。如下图，上下文是浮点数的向量，将具有较高值的单元格分配更亮的颜色来可视化颜色的矢量。可以在设置模型时设置上下文向量的大小。通常为编码器RNN中隐藏单元的数量，此处可视化显示大小为 4 的向量，但在实际应用中，上下文向量的大小可能为 256、512 或 1024。

<p align="center"><img src="/legacy/AI%E4%B8%8E%E8%A7%86%E8%A7%89%E5%9F%BA%E7%A1%80/imgs/context-vector.svg" width="740" height="281"></p>

根据设计，RNN 在每个时间步长接受两个输入：一个输入（在编码器的情况下，输入句子中的一个单词）和一个隐藏状态。词向量通常是在一个大型语料库上学习得到的，这样的技术称为词嵌入（Word Embedding）。这些将单词转换为向量空间，以捕获单词的许多含义/语义信息（例如 国王 - 男人 + 女人 = 女王）。

<p align="center"><img src="/legacy/AI%E4%B8%8E%E8%A7%86%E8%A7%89%E5%9F%BA%E7%A1%80/imgs/word-embedding.svg" width="740" height="335"></p>

我们需要在处理输入词之前将其转换为向量。该转换是使用词嵌入算法完成的。我们可以使用预先训练的嵌入，也可以在数据集上训练我们自己的嵌入。嵌入大小为 200 或 300 的向量是典型的，为了简单起见，我们展示了大小为 4 的向量。

#### 二、BERT

BERT是Bidirectional Encoder Representations from Transformers的简称，该模型用Transformer模块堆叠而成，提出一种用大量未标注数据对模型进行预训练（词预测任务MLM和连续语句判断任务NSP），然后用预训练模型在目标训练集上进行微调。

##### （一）输入/输出表示形式

BERT采用WordPiece[1]的表示形式

<p align="center"><img src="/legacy/AI%E4%B8%8E%E8%A7%86%E8%A7%89%E5%9F%BA%E7%A1%80/imgs/wordpiece.svg" width="740" height="370"></p>
<p align="center">图5. WordPiece</p>

WP = TE + SE + PE

- 两个特殊标记
  - [CLS]：起始标记，同时对应的输出向量表示分类结果（Classification）
  - [SEP]：分隔标记（Separate），分隔两个不同的句子

- TE：词编码（词嵌入）
- SE：段编码，指示该单词从属与那个分段（句子）
- PE：位置编码

##### （二）预训练任务

用大量未标注的数据集（如维基百科等语料）来构造一系列简单的预训练任务。

##### （三）词预测MLM

Masked Language Model(LML)，训练模型token-level的能力，使其能够关注token之间的联系。随机在语料
中挑选15%的单词进行处理，
- 以80%的概率将这些单词替换为[MASK]特殊标记
- 以10%的概率用词表中的随机单词替换这些单词
- 以10%的概率保持不变

<p align="center"><img src="/legacy/AI%E4%B8%8E%E8%A7%86%E8%A7%89%E5%9F%BA%E7%A1%80/imgs/bert-mlm.svg" width="740" height="354"></p>
<p align="center">图6. 词预测MLM</p>

##### （四）连续语句判断NSP

Next Sentence Prediction(NSP)，训练模型sentence-level的能力，使其能够关注两个语句之间的联系。随机在语料中抽选连续的两个语句，并以50%的概率用随机语句来替代第二个语句，让模型学习判断两个语句是不是
连续的（通常在该任务中能达到97%-98%的准确率）。

<p align="center"><img src="/legacy/AI%E4%B8%8E%E8%A7%86%E8%A7%89%E5%9F%BA%E7%A1%80/imgs/bert-nsp.svg" width="740" height="370"></p>
<p align="center">图7. 连续语句判断NSP</p>

##### （五）迁移学习

BERT复用预训练模型权重之后，在目标数据集和任务上对所有权重进行微调。常见NLP任务的输入输出形式如
下图所示：

<p align="center"><img src="/legacy/AI%E4%B8%8E%E8%A7%86%E8%A7%89%E5%9F%BA%E7%A1%80/imgs/bert-transfer.svg" width="740" height="370"></p>
<p align="center">图8. 迁移学习</p>

**参考文献**

[1] Google’s Neural Machine Translation System: Bridging the Gap between Human and Machine Translation

### 2.5.2 神经网络结构搜索（NAS）

<p align="center"><img src="/legacy/AI%E4%B8%8E%E8%A7%86%E8%A7%89%E5%9F%BA%E7%A1%80/imgs/nas-overview.svg" width="760" height="336"></p>
<p align="center">图1. 翻译视作盲盒</p>

#### 一、引言

神经网络架构搜索（NAS）是一种自动搜索最优神经网络架构的方法。通过使用NAS，研究人员可以避免手动设计网络架构的繁琐过程，从而节省时间和精力。本教程将介绍NAS的基本概念、方法和实现步骤。

#### 二、基本概念

* 网络架构：神经网络的结构，包括层数、每层的神经元数量、激活函数等。

* 搜索空间：所有可能的网络架构组成的集合。

* 搜索算法：用于在搜索空间中寻找最优网络架构的算法。

#### 三、NAS方法

* 基于梯度的方法：使用梯度信息搜索最优网络架构。例如，遗传算法、进化策略等。

* 基于强化学习的方法：使用强化学习算法搜索最优网络架构。例如，Proximal Policy Optimization (PPO)、Soft Actor-Critic (SAC)等。

* 基于元学习方法：使用元学习算法学习如何搜索最优网络架构。例如，MAML (Model-Agnostic Meta-Learning)、FOMAML (First-Order MAML)等。

#### 四、NAS实现步骤

1. 定义搜索空间：确定网络架构的组成部分，例如层数、每层的神经元数量、激活函数等。

2. 设计搜索算法：选择一种NAS方法，并实现相应的搜索算法。

3. 训练搜索算法：使用训练数据集训练搜索算法，使其能够搜索最优网络架构。

4. 搜索最优网络架构：使用搜索算法在搜索空间中搜索最优网络架构。

5. 评估最优网络架构：使用验证数据集评估搜索到的最优网络架构的性能。

6. 应用最优网络架构：将最优网络架构应用到实际任务中。
