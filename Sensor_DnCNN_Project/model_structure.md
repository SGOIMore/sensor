# 我的 1D-DnCNN 模型结构图

```mermaid
graph TD
    %% --- 定义样式 ---
    classDef data fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#0d47a1;
    classDef layer fill:#fff3e0,stroke:#e65100,stroke-width:2px,color:#e65100;
    classDef block fill:#fff8e1,stroke:#ffb300,stroke-width:2px,stroke-dasharray: 5 5,color:#ff6f00;
    classDef op fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#1b5e20;
    classDef note fill:#fbe9e7,stroke:#d84315,stroke-width:1px,color:#bf360c,font-size:11px;

    %% --- 主体结构 ---

    %% 1. 输入与分流
    Input["输入信号 X<br>Input: 含噪扫频信号"]:::data -->|Shape: 1x8000| Split(("分流节点"))

    %% 2. 深度残差网络分支
    subgraph "残差预测网络 (Residual Predictor)"
        Split -->|"路径 A: 送入网络提取特征"| L1
        
        %% 头层
        L1["Layer 1: Head<br>Conv1d + ReLU"]:::layer
        L1 -->|"特征: 64x8000"| BodyStart

        %% 中间层堆叠
        subgraph "Layer 2 ~ 16: Body Stack (重复 15 次)"
            BodyStart["Conv1d<br>k=7, c=64"]:::layer --> BN["BatchNorm1d"]:::layer
            BN --> Act["ReLU"]:::layer
        end
        Act -- 深度特征映射 --> L17

        %% 尾层 (注意：这里加了引号，应该能解决报错)
        L17["Layer 17: Tail<br>Conv1d "]:::layer
    end

    %% 3. 残差计算与输出
    L17 -->|"预测出的残差 R<br>(带外干扰 + 全频噪声)"| Subtract(("相减运算<br>Y = X - R")):::op
    Split -->|"路径 B: 原始信号直连 (Skip Connection)"| Subtract
    
    Subtract --> Output["最终输出 Y<br>Output: 纯净目标信号"]:::data
    Output -.->|"目标: 2k-3k Hz 带通信号"| ShapeOut["Shape: 1x8000"]:::data

    %% --- 关键注释 ---
    NoteK7["关键改动: Kernel Size = 7<br>增大感受野以捕获时域特征"] -.- L1
    NoteBN["关键保留: BatchNorm1d<br>稳定分布，加速收敛"] -.- BN
    NoteRes["核心策略: 残差学习<br>模型专注于预测不需要的成分"] -.- Subtract
```