
## 第一部分：LSTM 的前向传播机制

LSTM 的核心在于引入了**细胞状态（Cell State）** $$\boldsymbol{c}_t$$ 和三个门控机制。输入序列为 $$\boldsymbol{x}_t \in \mathbb{R}^{M}$$，上一时刻隐状态为 $$\boldsymbol{h}_{t-1} \in \mathbb{R}^D$$，细胞状态为 $$\boldsymbol{c}_{t-1} \in \mathbb{R}^D$$。$$\sigma$$ 为 Sigmoid 函数，$$\odot$$ 为逐元素相乘（Hadamard积）。

**计算步骤如下：**
1. **计算三个门**：
   * 输入门 $$\boldsymbol{i}_t = \sigma(\boldsymbol{x}_t \boldsymbol{W}_i + \boldsymbol{h}_{t-1} \boldsymbol{U}_i + \boldsymbol{b}_i)$$
   * 遗忘门 $$\boldsymbol{f}_t = \sigma(\boldsymbol{x}_t \boldsymbol{W}_f + \boldsymbol{h}_{t-1} \boldsymbol{U}_f + \boldsymbol{b}_f)$$
   * 输出门 $$\boldsymbol{o}_t = \sigma(\boldsymbol{x}_t \boldsymbol{W}_o + \boldsymbol{h}_{t-1} \boldsymbol{U}_o + \boldsymbol{b}_o)$$
2. **计算候选状态**：
   * $$\tilde{\boldsymbol{c}}_t = \tanh(\boldsymbol{x}_t \boldsymbol{W}_c + \boldsymbol{h}_{t-1} \boldsymbol{U}_c + \boldsymbol{b}_c)$$
3. **更新细胞状态**：
   * $$\boldsymbol{c}_t = \boldsymbol{f}_t \odot \boldsymbol{c}_{t-1} + \boldsymbol{i}_t \odot \tilde{\boldsymbol{c}}_t$$
4. **计算当前隐状态**：
   * $$\boldsymbol{h}_t = \boldsymbol{o}_t \odot \tanh(\boldsymbol{c}_t)$$

---

## 第二部分：LSTM 反向传播（BPTT）最详尽推导

假设总损失为 $$L$$。定义梯度为 $$\delta \boldsymbol{h}_t = \frac{\partial L}{\partial \boldsymbol{h}_t}$$，$$\delta \boldsymbol{c}_t = \frac{\partial L}{\partial \boldsymbol{c}_t}$$。

### 2.1 输出状态的反向分流（从 $$\boldsymbol{h}_t$$ 开始）
基于前向公式 $$\boldsymbol{h}_t = \boldsymbol{o}_t \odot \tanh(\boldsymbol{c}_t)$$，当已知 $$\delta \boldsymbol{h}_t$$ 时，梯度兵分两路：
*   **去往输出门 $$\boldsymbol{o}_t$$**：$$\delta \boldsymbol{o}_t = \delta \boldsymbol{h}_t \odot \tanh(\boldsymbol{c}_t)$$
*   **去往细胞状态 $$\boldsymbol{c}_t$$**：$$\delta \boldsymbol{c}_t^{(h)} = \delta \boldsymbol{h}_t \odot \boldsymbol{o}_t \odot (1 - \tanh^2(\boldsymbol{c}_t))$$

### 2.2 细胞状态的反向推导与梯度汇聚
基于前向公式 $$\boldsymbol{c}_t = \boldsymbol{f}_t \odot \boldsymbol{c}_{t-1} + \boldsymbol{i}_t \odot \tilde{\boldsymbol{c}}_t$$，此时 $$\boldsymbol{c}_t$$ 处接收到的**总梯度**包含两部分（注意：若在最后一步 $$T$$，则无未来项，仅由 $$\delta \boldsymbol{h}_T$$ 反推）：
$$
 \delta \boldsymbol{c}_t = \underbrace{\delta \boldsymbol{c}_t^{(h)}}_{\text{来自当前输出}} + \underbrace{\delta \boldsymbol{c}_t^{(future)}}_{\text{来自未来 } t+1 \text{ 时刻}} 
$$
拿着总梯度 $$\delta \boldsymbol{c}_t$$，向各个分支求导：
*   **去往遗忘门**：$$\delta \boldsymbol{f}_t = \delta \boldsymbol{c}_t \odot \boldsymbol{c}_{t-1}$$
*   **去往输入门**：$$\delta \boldsymbol{i}_t = \delta \boldsymbol{c}_t \odot \tilde{\boldsymbol{c}}_t$$
*   **去往候选状态**：$$\delta \tilde{\boldsymbol{c}}_t = \delta \boldsymbol{c}_t \odot \boldsymbol{i}_t$$
*   **去往上一时刻细胞状态（直接路径）**：$$\delta \boldsymbol{c}_{t-1} = \delta \boldsymbol{c}_t \odot \boldsymbol{f}_t$$

### 2.3 穿过激活函数计算局部梯度
得到各个门和状态的梯度后，穿过 Sigmoid/Tanh 求导：
*   $$\delta \boldsymbol{z}_o = \delta \boldsymbol{o}_t \odot \boldsymbol{o}_t \odot (1 - \boldsymbol{o}_t)$$
*   $$\delta \boldsymbol{z}_f = \delta \boldsymbol{f}_t \odot \boldsymbol{f}_t \odot (1 - \boldsymbol{f}_t)$$
*   $$\delta \boldsymbol{z}_i = \delta \boldsymbol{i}_t \odot \boldsymbol{i}_t \odot (1 - \boldsymbol{i}_t)$$
*   $$\delta \boldsymbol{z}_c = \delta \tilde{\boldsymbol{c}}_t \odot (1 - \tilde{\boldsymbol{c}}_t^2)$$

### 2.4 计算参数梯度与向 $$\boldsymbol{h}_{t-1}$$ 传递的梯度
*   **参数梯度**：$$\frac{\partial L}{\partial \boldsymbol{W}_*} = \boldsymbol{x}_t^T \delta \boldsymbol{z}_*$$，同理算 $$\boldsymbol{U}_*$$ 和 $$\boldsymbol{b}_*$$。
*   **向上一时刻隐状态 $$\boldsymbol{h}_{t-1}$$ 传递**：因为 $$\boldsymbol{h}_{t-1}$$ 参与了四个门控的计算，梯度必须直接相加：
    $$
 \delta \boldsymbol{h}_{t-1} = \boldsymbol{U}_f^T \delta \boldsymbol{z}_f + \boldsymbol{U}_i^T \delta \boldsymbol{z}_i + \boldsymbol{U}_o^T \delta \boldsymbol{z}_o + \boldsymbol{U}_c^T \delta \boldsymbol{z}_c 
$$

---

## 第三部分：深度答疑——关于反向梯度的严密推导与论证

针对学习过程中产生的核心疑问，展开极其严密的公式推导与计算图论证。

### 3.1 $$\delta \boldsymbol{c}_t$$ 与 $$\delta \boldsymbol{c}_{t-1}$$ 为什么看起来公式不同？
**答疑**：它们在计算图中处于不同的处理阶段，一个是**汇聚（Fan-in）**，一个是**分发与传递（Fan-out）**。

*   **推导 $$\delta \boldsymbol{c}_t$$（汇聚点）**：
    在 $$t$$ 时刻，$$\boldsymbol{c}_t$$ 位于计算图的中间节点。它既影响了当前输出 $$\boldsymbol{h}_t$$，也作为输入传给了未来 $$t+1$$ 时刻的 $$\boldsymbol{c}_{t+1}$$。根据多元复合函数求导：
    $$
 \delta \boldsymbol{c}_t = \frac{\partial L}{\partial \boldsymbol{c}_t} = \underbrace{\frac{\partial L}{\partial \boldsymbol{h}_t} \frac{\partial \boldsymbol{h}_t}{\partial \boldsymbol{c}_t}}_{\text{来自当前输出}} + \underbrace{\frac{\partial L}{\partial \boldsymbol{c}_{t+1}} \frac{\partial \boldsymbol{c}_{t+1}}{\partial \boldsymbol{c}_t}}_{\text{来自未来 } t+1}
$$
    代入前向公式 $$\boldsymbol{h}_t = \boldsymbol{o}_t \odot \tanh(\boldsymbol{c}_t)$$ 和 $$\boldsymbol{c}_{t+1} = \boldsymbol{f}_{t+1} \odot \boldsymbol{c}_t + \dots$$：
    $$
 \delta \boldsymbol{c}_t = \underbrace{\left[ \delta \boldsymbol{h}_t \odot \boldsymbol{o}_t \odot (1 - \tanh^2(\boldsymbol{c}_t)) \right]}_{\delta \boldsymbol{c}_t^{(h)}：第一张截图公式} + \underbrace{\left[ \delta \boldsymbol{c}_{t+1} \odot \boldsymbol{f}_{t+1} \right]}_{\delta \boldsymbol{c}_t^{(future)}：未来传回} \quad \text{--- (公式A)} 
$$

*   **推导 $$\delta \boldsymbol{c}_{t-1}$$（传递点）**：
    当我们拿着完整的 $$\delta \boldsymbol{c}_t$$ 往回走时，由于 $$\boldsymbol{c}_t = \boldsymbol{f}_t \odot \boldsymbol{c}_{t-1} + \boldsymbol{i}_t \odot \tilde{\boldsymbol{c}}_t$$，求 $$\boldsymbol{c}_{t-1}$$ 的梯度不仅要算直接相乘项，还要算通过 $$\boldsymbol{h}_{t-1}$$ 绕路的项：
    $$
 \delta \boldsymbol{c}_{t-1} = \underbrace{\left[ \delta \boldsymbol{c}_t \odot \boldsymbol{f}_t \right]}_{\text{直接路径（第二张截图）}} + \underbrace{\left[ \delta \boldsymbol{h}_{t-1} \odot \boldsymbol{o}_{t-1} \odot (1 - \tanh^2(\boldsymbol{c}_{t-1})) \right]}_{\text{间接路径}} \quad \text{--- (公式B)} 
$$
    **结论**：公式A描述的是 $$\boldsymbol{c}_t$$ 如何**接收**梯度（包含未来源），公式B描述的是 $$\boldsymbol{c}_{t-1}$$ 如何**接收**梯度（包含两条路径）。它们代表了计算图上相邻两个状态节点的不同解析式。

### 3.2 最后一步 $$T$$，$$\delta \boldsymbol{c}_T$$ 的推导为何没有 $$\delta \boldsymbol{c}_{T+1}$$？
**答疑**：因为在时间轴的终点，损失 $$L$$ 直接依赖于 $$\boldsymbol{h}_T$$，此时没有 $$T+1$$ 状态。
*   **推导**：令损失为 $$L = L(\boldsymbol{h}_T)$$，我们已知 $$\delta \boldsymbol{h}_T = \frac{\partial L}{\partial \boldsymbol{h}_T}$$。
    根据链式法则：
    $$
 \delta \boldsymbol{c}_T = \frac{\partial L}{\partial \boldsymbol{c}_T} = \frac{\partial L}{\partial \boldsymbol{h}_T} \frac{\partial \boldsymbol{h}_T}{\partial \boldsymbol{c}_T} 
$$
    前向公式 $$\boldsymbol{h}_T = \boldsymbol{o}_T \odot \tanh(\boldsymbol{c}_T)$$，对 $$\boldsymbol{c}_T$$ 求偏导：
    $$
 \frac{\partial \boldsymbol{h}_T}{\partial \boldsymbol{c}_T} = \boldsymbol{o}_T \odot (1 - \tanh^2(\boldsymbol{c}_T)) 
$$
    代回原式：
    $$
 \delta \boldsymbol{c}_T = \delta \boldsymbol{h}_T \odot \boldsymbol{o}_T \odot (1 - \tanh^2(\boldsymbol{c}_T)) 
$$
    **结论**：此时公式A中的未来项 $$\delta \boldsymbol{c}_{T+1} \odot \boldsymbol{f}_{T+1}$$ 不存在（值为 0），推导完全成立。

### 3.3 为什么 $$\boldsymbol{h}_t$$ 和 $$\boldsymbol{c}_t$$ 传向 $$t+1$$ 的梯度是分开计算的？
**答疑**：因为在前向计算图中，$$\boldsymbol{h}_t$$ 和 $$\boldsymbol{c}_t$$ 流向 $$t+1$$ 的**物理路径完全不同**。
*   **$$\boldsymbol{h}_t$$ 的流向（参与门控）**：在 $$t+1$$ 时刻，$$\boldsymbol{h}_t$$ 作为输入，参与了四个线性组合：
    $$
 \boldsymbol{z}_f = \boldsymbol{W}_f \boldsymbol{x}_{t+1} + \boldsymbol{U}_f \boldsymbol{h}_t + \boldsymbol{b}_f \quad \text{等} 
$$
    因此，反向推导时，$$\delta \boldsymbol{h}_t$$ 来自于四个权重的转置乘激活导数：
    $$
 \delta \boldsymbol{h}_t = \boldsymbol{U}_f^T \delta \boldsymbol{z}_{f_{t+1}} + \boldsymbol{U}_i^T \delta \boldsymbol{z}_{i_{t+1}} + \boldsymbol{U}_o^T \delta \boldsymbol{z}_{o_{t+1}} + \boldsymbol{U}_c^T \delta \boldsymbol{z}_{c_{t+1}} 
$$
*   **$$\boldsymbol{c}_t$$ 的流向（线性相加）**：在 $$t+1$$ 时刻，$$\boldsymbol{c}_t$$ 直接与前向保存的遗忘门相乘：
    $$
 \boldsymbol{c}_{t+1} = \boldsymbol{f}_{t+1} \odot \boldsymbol{c}_t + \dots 
$$
    因此，反向推导时，$$\delta \boldsymbol{c}_t$$ 直接等于 $$t+1$$ 步传回的梯度乘遗忘门：
    $$
 \delta \boldsymbol{c}_t^{(future)} = \delta \boldsymbol{c}_{t+1} \odot \boldsymbol{f}_{t+1} 
$$
    **结论**：前向分离导致反向分离。$$\boldsymbol{h}_t$$ 的梯度需经过矩阵乘法和 Sigmoid 导数，而 $$\boldsymbol{c}_t$$ 的梯度只需经过逐元素乘法。

### 3.4 既然损失全从最后 $$\boldsymbol{h}_T$$ 进，为何还要把 $$\boldsymbol{h}$$ 和 $$\boldsymbol{c}$$ 拆开算？
**答疑**：如果不拆开，仅靠 $$\delta \boldsymbol{h}_T$$ 一路反向传播，**会漏掉梯度**。
*   **推导**：我们要算 $$\delta \boldsymbol{c}_{T-1}$$。如果只顺着 $$\boldsymbol{h}$$ 的图走，由于 $$\boldsymbol{c}_{T-1}$$ 影响了 $$\boldsymbol{h}_{T-1}$$（$$\boldsymbol{h}_{T-1} = \boldsymbol{o}_{T-1} \odot \tanh(\boldsymbol{c}_{T-1})$$），路径能通。但如果只看 $$\boldsymbol{h}_{T-1}$$，是**看不到** $$\boldsymbol{c}_{T-1}$$ 直接向 $$\boldsymbol{c}_T$$ 传递的路径的。
    如果漏掉直接路径，得到的将是：
    $$
 \text{错误梯度} = \delta \boldsymbol{h}_{T-1} \odot \boldsymbol{o}_{T-1} \odot (1 - \tanh^2(\boldsymbol{c}_{T-1})) 
$$
    **结论**：必须将 $$\boldsymbol{c}$$ 设为独立的中间变量，才能利用公式B中的直接加法项 $$\delta \boldsymbol{c}_T \odot \boldsymbol{f}_T$$ 捕获经由加法节点直接传回的梯度。

### 3.5 为什么在 LSTM 中，梯度必须直接相加？（数学与拓扑严密论证）

**1. 从微积分的全导数法则看**
在 LSTM 的 $$t$$ 时刻，$$\boldsymbol{h}_{t-1}$$ 作为一个单一的变量，同时被输入到了四个不同的门控函数中：
$$
 \boldsymbol{f}_t = \sigma(\dots + \boldsymbol{U}_f \boldsymbol{h}_{t-1}), \quad \boldsymbol{i}_t = \sigma(\dots + \boldsymbol{U}_i \boldsymbol{h}_{t-1}), \quad \dots 
$$
这意味着，当 $$\boldsymbol{h}_{t-1}$$ 发生微小变化时，它同时引起了 $$\boldsymbol{f}_t, \boldsymbol{i}_t, \boldsymbol{o}_t, \tilde{\boldsymbol{c}}_t$$ 四个变量的变化，进而影响了最终损失 $$L$$。
根据多元复合函数的全导数公式，多元变量的总导数就是各个偏导数之和：
$$
 \frac{dL}{d\boldsymbol{h}_{t-1}} = \frac{\partial L}{\partial \boldsymbol{f}_t}\frac{\partial \boldsymbol{f}_t}{\partial \boldsymbol{h}_{t-1}} + \frac{\partial L}{\partial \boldsymbol{i}_t}\frac{\partial \boldsymbol{i}_t}{\partial \boldsymbol{h}_{t-1}} + \frac{\partial L}{\partial \boldsymbol{o}_t}\frac{\partial \boldsymbol{o}_t}{\partial \boldsymbol{h}_{t-1}} + \frac{\partial L}{\partial \tilde{\boldsymbol{c}}_t}\frac{\partial \tilde{\boldsymbol{c}}_t}{\partial \boldsymbol{h}_{t-1}} 
$$
同理，对于 $$\boldsymbol{c}_{T-1}$$ 的两条路径（直接影响 $$\boldsymbol{c}_T$$ 和通过 $$\boldsymbol{h}_{T-1}$$ 影响 $$\boldsymbol{c}_T$$），也是因为 $$\boldsymbol{c}_{T-1}$$ 作为自变量，通过两个并行的函数导致了损失的变化，其全导数必须把两条路径的偏导数加起来：
$$
 \delta \boldsymbol{c}_{T-1} = \frac{\partial L}{\partial \boldsymbol{c}_{T-1}} = \underbrace{\frac{\partial L}{\partial \boldsymbol{h}_{T-1}} \frac{\partial \boldsymbol{h}_{T-1}}{\partial \boldsymbol{c}_{T-1}}}_{\text{经由 } \boldsymbol{h}_{T-1}} + \underbrace{\frac{\partial L}{\partial \boldsymbol{c}_T} \frac{\partial \boldsymbol{c}_T}{\partial \boldsymbol{c}_{T-1}}}_{\text{直接路径}} 
$$

**2. 从计算图的“扇出/扇入”看**
*   **前向传播（Fan-out）**：$$\boldsymbol{h}_{t-1}$$ 或 $$\boldsymbol{c}_{t-1}$$ 在图上“扇出”了多条边，并行参与了下游多个节点的计算。
*   **反向传播（Fan-in）**：到了反向传播时，这多条边各自带着梯度回来，同时在原点节点处“扇入”。**计算图的铁律规定：多条边指向同一个节点时，必须将梯度累加（Sum）。**
代码实现里，这就是为什么你会看到 `dc_prev = dc_direct + dc_indirect` 或 `dh_prev += ...` 这样的操作。它们物理意义不同（一个代表直接影响，一个代表通过改变门控产生的间接影响），相加才能得到真实的全导数。

### 3.6 为什么有的分支能相加，有的不能？（反例严密论证）
**可相加的条件**：前向传播是**加法/线性并行组合**（如 LSTM 的门控计算）。
*   **反例 1（非线性竞争 —— Maxout 或 ReLU）**：
    前向 $$y = \max(x_1, x_2)$$。设 $$x_1=5, x_2=2$$，则 $$y=5$$。
    反向推导时，$$\frac{\partial y}{\partial x_1} = 1$$，$$\frac{\partial y}{\partial x_2} = 0$$。
    若 $$\delta y = 1$$，则 $$\delta x_1 = 1$$，$$\delta x_2 = 0$$。
    **错误相加**：假如你错误地把未选中的 $$x_2$$ 也算作 $$\delta y \cdot 1$$ 并相加，结果将完全偏离方向。这被称为“硬路由”，未选中的分支必须被**截断（mask）为0**。
*   **反例 2（拼接 Concat）**：
    前向 $$y = [x_1, x_2]$$，$$x_1$$ 是 $$10$$ 维，$$x_2$$ 是 $$20$$ 维，$$y$$ 是 $$30$$ 维。
    反向推导时，我们收到 $$\delta y$$（$$30$$ 维）。求 $$\delta x_1$$ 是取前 $$10$$ 维，$$\delta x_2$$ 是取后 $$20$$ 维。
    **错误相加**：维度不匹配，物理空间不同，反向操作是**切片（Slice）**而非相加。

---

## 第四部分：LSTM 的结构优化与 GRU 的诞生

由于 LSTM 参数多、结构相对复杂，业界走向了两大优化方向，最终凝结成了 **GRU（门控循环单元）**：

1.  **状态融合**：废弃独立的 $$\boldsymbol{c}_t$$，只保留一个隐状态 $$\boldsymbol{h}_t$$ 同时承载长短期记忆。
2.  **门控耦合 ($$i_t = 1 - f_t$$)**：遗忘与输入在逻辑上此消彼长。GRU 抛弃了输入门，只算一个**更新门 $$\boldsymbol{z}_t$$**，用 $$1-\boldsymbol{z}_t$$ 代表遗忘。

**GRU 核心前向公式：**
*   更新门：$$\boldsymbol{z}_t = \sigma(\boldsymbol{W}_z \boldsymbol{x}_t + \boldsymbol{U}_z \boldsymbol{h}_{t-1})$$
*   重置门：$$\boldsymbol{r}_t = \sigma(\boldsymbol{W}_r \boldsymbol{x}_t + \boldsymbol{U}_r \boldsymbol{h}_{t-1})$$
*   候选状态：$$\tilde{\boldsymbol{h}}_t = \tanh(\boldsymbol{W}_h \boldsymbol{x}_t + \boldsymbol{U}_h (\boldsymbol{r}_t \odot \boldsymbol{h}_{t-1}))$$
*   状态更新：$$\boldsymbol{h}_t = (1 - \boldsymbol{z}_t) \odot \boldsymbol{h}_{t-1} + \boldsymbol{z}_t \odot \tilde{\boldsymbol{h}}_t$$

**GRU 防梯度消失机制**：在求 $$\delta \boldsymbol{h}_{t-1}$$ 时，直接路径的梯度为 $$\delta \boldsymbol{h}_t \odot (1-\boldsymbol{z}_t)$$。若 $$\boldsymbol{z}_t \approx 0$$，梯度就能无损地通过加法节点直接传回，像 ResNet 的 Shortcut 一样。

---

## 第五部分：GRU 在现代大模型中的“重生”

在 Transformer 一统天下的今天，GRU 转为**“效率优化组件”**：
*   **端侧部署**：参数量少（省 1/3）、推理功耗极低。在车机语音、手机端侧，GRU 能以极低功耗实现大模型的部分功能。
*   **长文本记忆控制器**：如字节跳动的 GRU-Mem，利用门控机制决定何时写入/退出记忆，大幅提升长上下文推理速度。
*   **混合架构**：与注意力机制结合，承担时序编码与轻量化生成任务。

---

## 第六部分：现代大模型的非线性激活：从门控思想到 SwiGLU

在以 DeepSeek、LLaMA 为代表的大模型中，其 Transformer 的 FFN 层并没有 GRU 层，但 GRU 的**“门控思想”**被完美移植到了激活函数中。

**Swish (SiLU)** 是一种自带自门控思想的平滑激活函数：
$$
 \text{Swish}(x) = x \cdot \sigma(x) 
$$
输入 $$x$$ 乘上自身的 Sigmoid 值，相当于输入自己决定自己的通过率。它处处平滑（不死亡），且负半轴保留微小负值，缓解了 ReLU 的神经元死亡问题。

**SwiGLU** 利用 Swish 构建了现代大模型的 FFN 标准：
$$
 \text{SwiGLU}(x) = \text{Swish}(x \boldsymbol{W}_1) \otimes (x \boldsymbol{W}_2) 
$$
在这里，$$(x\boldsymbol{W}_2)$$ 充当了静态的**特征选择器（门控）**，动态决定第一路分支中哪些特征应该被放大。虽然这里的门控不再是依赖时序（$$h_{t-1}$$）的 GRU 式动态门控，但“**用信号筛选信号**”的核心思想一脉相承，且极其适合 GPU 的并行矩阵计算。

---

**终极总结**：从 LSTM 精确剥离的多级门控，到 GRU 优雅至极的双门耦合，再到 SwiGLU 在 Transformer 中“去时序化”的门控移植。门控机制（Gating）与加法捷径（Additive Shortcut）这一核心思想，始终贯穿在深度学习的发展脉络中，以更高效的形态在新时代大模型架构中焕发着生机。