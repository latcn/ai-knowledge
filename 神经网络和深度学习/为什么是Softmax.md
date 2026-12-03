
---

**为什么是** **Softmax？梯度为什么是** $$\mathbf{\hat{y}} - \mathbf{y}$$

**1.** **我们要一个“得分** **→** **概率”的函数**

线性层输出 $$mathbf{z} = (z_0, \ldots, z_{C-1})) 是任意实数，需转换为概率分布 $$mathbf{p}) 满足：

1. (p_c > 0)（概率非负）

2. $$sum_c p_c = 1)（归一化）

3. 仅依赖类间差 (z_c - z_k)（整体平移不应改变预测）

**推导：这三条唯一决定了** **$$exp)**

假设形式为归一化的逐元素函数：  
$$p_c = \frac{f(z_c)}{\sum_k f(z_k)} $$  
由条件3（平移不变性）：  
$$p_c$$$$(\mathbf{z} + a\mathbf{1}) = p_c$$mathbf{z}) $$  
即：  
$$\frac{f(z_c + a)}{\sum_k f(z_k + a)} = \frac{f(z_c)}{\sum_k f(z_k)} $$  
对任意 (z) 成立，故对任意 (c, k)：  
$$\frac{f(z_c + a)}{f(z_k + a)} = \frac{f(z_c)}{f(z_k)} $$  
令 (z_k = 0)，记 (f(0) = f_0)：  
$$\frac{f(z_c + a)}{f(a)} = \frac{f(z_c)}{f_0} \implies f(z_c + a) = f(z_c) \cdot \frac{f(a)}{f_0} $$  
定义 (g(a) = \frac{f(a)}{f_0})，则：  
$$f(z + a) = g(a) \cdot f(z) $$  
再令 (z = b)、(a = c) 并交换：  
$$f(b + c) = g(c) f(b) $$  
$$f(b + c) = g(b) f(c) $$  
两式相除得：  
$$g(c) = g(b) $$  
故 (g(a)) 与自变量无关，矛盾。更直接地：  
$$f(z + a + b) = g(b) f(z + a) = g(b) g(a) f(z) $$  
$$f(z + a + b) = g(a + b) f(z) $$  
$$g(a + b) = g(a) g(b) $$  
这是指数函数的柯西函数方程，连续条件下的唯一解为：  
$$g(a) = e^{\lambda a} $$  
故：  
$$f(z) = f_0 e^{\lambda z} $$  
代入归一化形式，常数被约掉：  
$$p_c = \frac{e^{\lambda z_c}}{\sum_k e^{\lambda z_k}} $$  
$$lambda) 可吸收进 (z) 的定义（改变温度），取 $$lambda = 1) 得 **Softmax**：  
$$p_c = \frac{\exp(z_c)}{\sum_{k=0}^{C-1} \exp(z_k)} $$  
**结论：指数由“平移不变+归一化”唯一确定，非拍脑袋选择。**

**2.** **交叉熵：从“编码长度”推导**

**2.1** **事件的自信息（单位nats）**  
模型预测事件概率为 (q)，其自信息（编码长度）：  
$$I(q) = -\ln q $$  
三条性质决定此形式：

· (q=1) 时 (I=0)（必然事件无需编码）

· (q) 越小，(I) 越长

· 独立事件长度可加：(-\ln(q_1 q_2) = -\ln q_1 - \ln q_2)

**2.2** **分布的期望编码长度（交叉熵）**  
真实分布为 $$mathbf{p})，用模型分布 $$mathbf{q}) 编码的平均长度：  
$$H$$mathbf{p}, \mathbf{q}) = -\sum_c p_c \ln q_c $$

**2.3** **分解：交叉熵** **=** **熵** **+** **KL散度**  
$$H$$mathbf{p}, \mathbf{q}) = -\sum_c p_c \ln q_c $$  
$$= -\sum_c p_c \ln p_c + \sum_c p_c \ln p_c - \sum_c p_c \ln q_c $$  
$$= H$$mathbf{p}) + \sum_c p_c \ln \left( \frac{p_c}{q_c} \right) $$  
$$= H$$mathbf{p}) + D_{\text{KL}}$$mathbf{p} \parallel \mathbf{q}) $$

· (H$$mathbf{p})) 是 $$mathbf{p}) 的熵，与模型无关

· (D_{\text{KL}}$$mathbf{p} \parallel \mathbf{q}) \geq 0)，仅当 $$mathbf{q} = \mathbf{p}) 时取等  
**最小化交叉熵等价于最小化KL散度，即让模型分布逼近真实分布。**

**2.4** **监督学习的one-hot标签**  
真实分布 $$mathbf{p}) 为 one-hot（第 (c^_)_ _位为1）：_  
_$$H$$mathbf{p}) = -\sum_c p_c \ln p_c = -1 \cdot \ln 1 = 0 $$_  
_$$D_{\text{KL}}$$mathbf{p} \parallel \mathbf{q}) = \sum_c p_c \ln \left( \frac{p_c}{q_c} \right) = 1 \cdot \ln \left( \frac{1}{q_{c^_}} \right) = -\ln q_{c^_} $$_  
**_交叉熵退化为真实类别的负对数：_**  
_$$H$$mathbf{p}, \mathbf{q}) = -\ln q_{c^_} $$

**3.** **组合：Softmax** **+** **交叉熵的显式公式**  
代入 $$mathbf{q} = \text{softmax}$$mathbf{z}))：  
$$q_{c^_} = \frac{\exp(z_{c^_})}{\sum_k \exp(z_k)} $$  
$$\ell = -\ln q_{c^_} = -\ln \left( \frac{\exp(z_{c^_})}{\sum_k \exp(z_k)} \right) $$  
$$= z_{c^_} - \ln \left( \sum_k \exp(z_k) \right) $$_  
_定义_ **_Log-Sum-Exp (LSE)_**_：_  
_$$\text{LSE}$$mathbf{z}) = \ln \left( \sum_k \exp(z_k) \right) $$_  
**_损失函数为：_**  
_$$\ell = -z_{c^_} + \text{LSE}$$mathbf{z}) $$  
**关键：(-\ln)** **与** **$$exp)** **抵消，得到线性项** **+ LSE。**

**4.** **对logits求梯度（路线A：用LSE）**

**4.1** **LSE的梯度**  
$$\text{LSE}$$mathbf{z}) = \ln S, \quad S = \sum_k \exp(z_k) $$  
$$\frac{\partial \text{LSE}}{\partial z_j} = \frac{1}{S} \cdot \frac{\partial S}{\partial z_j} = \frac{\exp(z_j)}{S} = q_j = p_j $$  
**LSE的梯度恰是Softmax输出。**

**4.2** **线性项梯度**  
$$\frac{\partial (-z_{c^_})}{\partial z_j} = -\delta_{j, c^_} = -y_j $$  
（因为 $$mathbf{y}) 是one-hot，(y_j = 1) 当且仅当 (j = c^*)。）

**4.3** **合并梯度**  
$$\frac{\partial \ell}{\partial z_j} = -y_j + p_j = p_j - y_j $$  
**向量形式：**  
$$\nabla_{\mathbf{z}} \ell = \mathbf{p} - \mathbf{y} $$

**5.** **路线B：用Softmax的雅可比验证**

**5.1** **Softmax的雅可比矩阵**  
$$p_k = \frac{\exp(z_k)}{S}, \quad S = \sum_m \exp(z_m) $$

· 当 (k = j)：  
$$\frac{\partial p_j}{\partial z_j} = \frac{\exp(z_j) S - \exp(z_j) \exp(z_j)}{S^2} = p_j (1 - p_j) $$

· 当 (k \neq j)：  
$$\frac{\partial p_k}{\partial z_j} = \frac{-\exp(z_k) \exp(z_j)}{S^2} = -p_k p_j $$  
合并：  
$$\frac{\partial p_k}{\partial z_j} = p_k $$delta_{k, j} - p_j) $$

**5.2** **代入交叉熵**  
$$\ell = -\sum_k y_k \ln p_k $$  
$$\frac{\partial \ell}{\partial z_j} = -\sum_k y_k \cdot \frac{1}{p_k} \cdot \frac{\partial p_k}{\partial z_j} $$  
$$= -\sum_k y_k \left( \frac{1}{p_k} \cdot p_k $$delta_{k, j} - p_j) \right) $$  
$$= -\sum_k y_k $$delta_{k, j} - p_j) $$  
$$= -y_j + \sum_k y_k p_j $$  
$$= -y_j + p_j \sum_k y_k $$  
$$= -y_j + p_j \quad $$text{因为 } \sum_k y_k = 1) $$  
**与路线A结果一致：**  
$$\frac{\partial \ell}{\partial z_j} = p_j - y_j $$

**6.** **梯度性质与优化特性**

**二阶导（Hessian）：**  
$$\frac{\partial^2 \ell}{\partial z_j \partial z_k} = \frac{\partial p_j}{\partial z_k} = p_j \delta_{j, k} - p_j p_k $$  
矩阵形式：  
$$H = \text{diag}$$mathbf{p}) - \mathbf{p} \mathbf{p}^\top $$  
可证 (H) 半正定（凸性）：  
$$\mathbf{v}^\top H \mathbf{v} = \sum_j p_j v_j^2 - $$sum_j p_j v_j)^2 = \text{Var}_{\mathbf{p}}(v) \geq 0 $$  
**损失关于** **$$mathbf{z})** **是凸的，全局最优唯一（数据不退化时）。**

**梯度为零条件：**  
$$\mathbf{p} - \mathbf{y} = \mathbf{0} \implies \mathbf{p} = \mathbf{y} $$  
即模型分布完全等于真实分布（完美预测）。

**7.** **链式到参数（不省略步骤）**

线性层：  
$$z_j = \sum_d W_{d, j} x_d + b_j $$

**对权重** **$$mathbf{W})：**  
$$\frac{\partial z_j}{\partial W_{d, j'}} = x_d \delta_{j, j'} $$  
$$\frac{\partial \ell}{\partial W_{d, j}} = \sum_{j'} \frac{\partial \ell}{\partial z_{j'}} \cdot \frac{\partial z_{j'}}{\partial W_{d, j}} = \frac{\partial \ell}{\partial z_j} \cdot x_d = (p_j - y_j) x_d $$  
矩阵形式：  
$$\nabla_{\mathbf{W}} \ell = \mathbf{x} $$mathbf{p} - \mathbf{y})^\top $$

**对偏置** **$$mathbf{b})：**  
$$\frac{\partial z_j}{\partial b_{j'}} = \delta_{j, j'} $$  
$$\frac{\partial \ell}{\partial b_j} = \frac{\partial \ell}{\partial z_j} = p_j - y_j $$  
向量形式：  
$$\nabla_{\mathbf{b}} \ell = \mathbf{p} - \mathbf{y} $$

**批量（B个样本）：**  
$$L = \frac{1}{B} \sum_n \ell_n $$  
$$\nabla_{\mathbf{W}} L = \frac{1}{B} \mathbf{X}^\top $$mathbf{P} - \mathbf{Y}) $$  
$$\nabla_{\mathbf{b}} L = \frac{1}{B} \sum_n $$mathbf{p}_n - \mathbf{y}_n) $$  
其中 $$mathbf{X} \in \mathbb{R}^{B \times D})，$$mathbf{P}, \mathbf{Y} \in \mathbb{R}^{B \times C})。

**8.** **数值稳定性：Log-Sum-Exp** **(LSE)** **的实现**

直接计算 $$exp$$mathbf{z})) 可能溢出。利用平移不变性：  
$$p_c = \frac{\exp(z_c - m)}{\sum_k \exp(z_k - m)} $$  
其中 (m = \max_k z_k)。对应：  
$$\ln p_c = (z_c - m) - \ln \left( \sum_k \exp(z_k - m) \right) $$  
这正是 torch.log_softmax 的实现，数值稳定。

**9.** **完整例子验证**

设 $$mathbf{z} = (2, 1, 0))，$$mathbf{y} = (0, 1, 0))：

· 前向：  
$$\exp$$mathbf{z}) = (7.389, 2.718, 1.000) $$  
$$S = 11.107 $$  
$$\mathbf{p} = (0.665, 0.245, 0.090) $$  
$$\ell = -\ln 0.245 \approx 1.4076 $$  
验证（LSE形式）：  
$$\text{LSE}$$mathbf{z}) = \ln 11.107 \approx 2.4076 $$  
$$\ell = -1 + 2.4076 = 1.4076 \quad $$text{正确}) $$

· 反向：  
$$\nabla_{\mathbf{z}} \ell = \mathbf{p} - \mathbf{y} = (0.665, 0.245 - 1, 0.090) = (0.665, -0.755, 0.090) $$  
验证：

a. 和为零：(0.665 - 0.755 + 0.090 = 0)（满足 (H \mathbf{1} = 0)）

b. 真实类梯度 (-0.755) 为负，其余为正（正确）

c. Hessian验证（例 $$mathbf{v} = (1, 0, 0))）：  
$$\mathbf{v}^\top H \mathbf{v} = p_0 (1 - p_0) > 0 $$

**10.** **全链条总结**

$$\mathbf{z} \xrightarrow{\text{softmax}} \mathbf{p} \xrightarrow{H$$mathbf{p}, \mathbf{q})} \ell = -\ln p_{c^_} = -z_{c^_} + \text{LSE}$$mathbf{z}) $$  
$$\nabla_{\mathbf{z}} \ell = \mathbf{p} - \mathbf{y} $$  
$$\nabla_{\mathbf{W}} \ell = \mathbf{x} $$mathbf{p} - \mathbf{y})^\top, \quad \nabla_{\mathbf{b}} \ell = \mathbf{p} - \mathbf{y} $$

**核心依据：**

· 用 $$exp)：平移不变+归一化 $$Rightarrow) 指数函数方程唯一解

· 用 (-\ln)：自信息的性质 $$Rightarrow) 交叉熵 = 熵 + KL散度

· 梯度 $$mathbf{p} - \mathbf{y})：LSE梯度是Softmax，线性项梯度是 (-\mathbf{y})

· 优化性：Hessian半正定 $$Rightarrow) 凸性

**一句话：**  
Softmax是“平移不变的归一化”唯一解，交叉熵是“编码真实分布的平均长度”。两者组合后 (-\ln \exp) 抵消，损失变为 (-z_{c^*} + \text{LSE}$$mathbf{z}))，其梯度恰为 $$mathbf{p} - \mathbf{y})，此式既是推导终点，也是反向传播起点。

---
