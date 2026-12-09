# OpenVLA 单卡 LoRA 微调与稳定性分析

本项目面向有限算力下的视觉—语言—动作模型复现与训练工程实践。在单张 A100 40GB 上完成 OpenVLA 推理、LIBERO-Spatial 闭环评测、LoRA 微调、Warm Start 和梯度裁剪对照实验。

[详细项目技术档案（中文）](project_record_zh.md) · [英文项目主页](../README.md)

## 工作内容

基于官方 OpenVLA 代码实现 Adapter 单独保存、训练步数管理、CSV 指标与显存记录；在梯度累积完成后、AdamW 更新前加入全局 L2 梯度裁剪及裁剪前范数监控；扩展 LIBERO 评测脚本，支持 Adapter 合并、动作反归一化及模型输出、实际执行指令与末端位移的逐步记录。

![对照视频](../assets/figures/rollout_comparison.gif)

展示为同一任务、同一初始状态编号的选定案例，不是整体成功率。

## 实验结果

| 指标 | 无裁剪 | 有裁剪 |
|---|---:|---:|
| 7001–10000步平均训练损失 | 3.2052 | 2.4842 |
| 平均动作 Token 准确率 | 29.48% | 37.62% |
| 平均归一化动作 L1 | 0.2400 | 0.1019 |
| 近零平移动作比例 | 85.56% | 67.49% |
| 小规模闭环任务成功次数 | 0/9 | 1/9 |

![Loss](../results/figures/01_warmstart_train_loss.png)

官方 Spatial 权重在相同评测协议下成功8/9次；原始 Base 与7000步 LoRA 分别为0/9。官方结果不等于自主微调结果。两组 Warm Start 均从同一7000步 Adapter 起步，重新初始化优化器，未严格匹配数据顺序与随机状态。训练指标来自训练过程而非独立验证集；低位移阈值由本项目定义，小样本成功率不能证明统计显著性。

![仿真成功率](../results/figures/06_success_rate.png)

详细复现步骤见 [reproduce.md](reproduce.md)，分析口径见 [analysis_notes.md](analysis_notes.md)。完整数据与图表均已附上。OpenVLA 原始检出 HEAD 为 `c8f03f48af692657d3060c19588038c7220e9af9`；LIBERO 目录缺少 Git 元数据，准确版本未知。完整环境锁定文件尚待补充，当前未宣称已在新机器端到端复现训练。详见 [provenance.md](provenance.md)。
