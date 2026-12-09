# OpenVLA 项目技术档案（2026 年 11–12 月）

本文件用于长期保存项目技术细节与实验依据，便于后续复盘及成果总结。记录实际完成的工作、失败实验、可核查的数字、实现位置及尚未解决的问题。主 README 用于项目展示，本文件提供更完整的技术记录。分析和展示材料由 AI 辅助整理，实验结果来自原始记录；不将上游已有实现或 AI 辅助产出描述为从零独立开发。

[项目主页](../README.md) · [中文主页](README_zh.md) · [复现指南](reproduce.md) · [分析口径](analysis_notes.md) · [版本记录](provenance.md)

## 1. 项目目标与实际完成范围

在单张 A100 40GB 的算力约束下，跑通 OpenVLA-7B 的视觉语言动作推理、LIBERO 闭环仿真、RLDS 数据加载、LoRA 参数高效微调和训练后评测。发现训练中期异常后，构造共享起点的梯度裁剪对照实验，并结合连续动作输出、机械臂末端实际位移与任务成功率分析策略失败现象。最终形成真实实验数据、可复现 CPU 分析脚本、图表与演示素材。

完成的是官方架构和数据流程基础上的微调、训练工程扩展、实验和诊断；不是从零预训练 7B 模型，也不是新 VLA 架构、真实机器人部署或完整 LIBERO 榜单评测。自主微调模型表现仍远低于官方 Spatial 权重。

## 2. 技术栈与实验配置

| 项目 | 记录 |
|---|---|
| 计算环境 | 恒源云单张 NVIDIA A100-SXM4-40GB；100GB 数据盘（项目记录） |
| 软件 | Python 3.11.8、PyTorch 2.2.1+cu121、torchvision 0.17.1+cu121（项目环境记录）；Transformers、PEFT、TensorFlow/TFDS、RLDS、robosuite、MuJoCo、W&B |
| 环境隔离 | `venv` 用于推理/仿真，`train_env311` 用于微调；完整依赖版本待补充 |
| 基座 / 参考模型 | 本地 `openvla-7b-base` / `openvla-libero-spatial`；远端精确 revision 未归档 |
| 训练集 | `libero_spatial_no_noops`；432 条轨迹、52,970 transitions，约 1.91GB（项目记录，原数据集未随仓库归档） |
| LoRA | rank=16，alpha=16，dropout=0，all-linear，Gaussian 初始化 |
| 精度 / 优化 | BF16，不使用 4-bit 量化；AdamW，恒定 lr=5e-4 |
| Batch | micro-batch=1，gradient accumulation=8，effective batch=8 |
| 数据 | image augmentation=True，shuffle buffer=1000 |
| 保存 | 每 1000 个 optimizer updates 保存 Adapter、Processor、动作统计量，不保存完整合并后的 7B 权重；Adapter 约359MB（项目记录） |
| 梯度裁剪 | 全局 L2 max_norm=1.0，累积完成后、optimizer.step 前执行；非有限梯度报错 |
| 评测 | LIBERO-Spatial 前3个任务 × 每任务3个初始状态，seed=7，center_crop=True，等待10步，最多220个策略控制步 |
| 源码版本 | OpenVLA HEAD `c8f03f48af692657d3060c19588038c7220e9af9`；LIBERO 精确 commit 未知 |

本表将源码/CSV 可核对信息与历史环境记录区分；未提供的完整依赖和权重哈希不补造。

## 3. 实验历史：从复现到诊断

| 阶段 | 实际执行 | 结果 / 意义 |
|---|---|---|
| 推理与仿真 | 加载基座与官方 LIBERO 权重，跑通模拟环境、图像输入及7维动作输出 | 确认基本推理链路可运行；解决离线权重缓存、数据盘配额和 LIBERO 导入路径问题（历史记录） |
| A：smoke_test | 20次优化器更新 | 验证前向、反向、显存和 CSV 记录链路 |
| B：spatial_lora_r16_3000steps | 独立训练3000步 | 最后一个更新的 loss=2.2290，accuracy=48.21%，L1=0.07913；初步仿真不理想，不能以训练末值宣称部署成功 |
| C：spatial_lora_r16_10000steps | 独立新训练，原计划10000步，中断；CSV 实际保存至7506步 | 保留7000步 Adapter 作为后续共同起点；不把7506步当成已保存的模型 |
| D：spatial_lora_r16_warmstart7000_to10000 | 从 C 的7000步 Adapter 重启 AdamW，额外3000步 | 8000步附近发生 loss 激增、动作准确率下降、L1 上升；最终未恢复到7000步附近水平 |
| E：spatial_lora_r16_gradclip7000_to10000 | 同一个7000步 Adapter，额外3000步，加入梯度裁剪、范数记录和非有限梯度保护 | 未出现与 D 相当的持续退化；完整3000步均有训练和梯度记录 |
| F：统一闭环评测 | 原始 Base、7k、10k无裁剪、10k有裁剪、官方 Spatial，各9次 | 总45次；成功次数依次0、0、0、1、8；不将探索阶段试验重复计入 |
| G：收尾 | 汇总原始数据，计算指标，制作图表、动作行为统计与同场景演示 | CPU 分析可重复运行，保留真实负结果；训练不再追加 |

注意：B 和 C 是不同的独立训练，不是同一条从3000步续接的轨迹。D/E 是两条分别从 C 的共同检查点分叉的训练；累计步数标签10000表示7k+3k，而不是额外训练10000步。

原始文件：[实验数据 ZIP](../data/openvla_analysis.zip)，其中包含五份训练 CSV、梯度记录、12份评测日志、三份代码快照和视频清单。正式45次评测由名称包含 `3tasks_3trials_seed7` 的五组日志组成。

## 4. 关键技术实现与原理

### 4.1 VLA 推理与动作链路

OpenVLA 将图像和自然语言任务指令作为输入，通过预训练视觉与语言模型自回归预测离散动作 token。动作 token 经 ActionTokenizer 解码、按对应数据集统计反归一化，形成7维控制动作（前三维平移、接着三维旋转、最后一维夹爪）。评测脚本虽然构造了机器人状态字段，但原始 OpenVLA 路径不将 proprioception 作为模型输入。仿真器接收动作后更新观测，模型再根据下一帧图像预测，实现闭环而不是一次生成完整轨迹。

工程改动：评测支持 `PeftModel.from_pretrained`、`merge_and_unload()`，显式读取 `norm_stats_path`、处理 `libero_spatial` 与 `libero_spatial_no_noops` 的 key 兼容；夹爪动作按上游约定二值化并反转符号，之后 `env.step()`。动作输出、实际执行指令与末端执行器位移逐步写入日志，终端仅打印前10步及之后每25步。

代码：[run_libero_eval_lora.py](../upstream_overrides/experiments/robot/libero/run_libero_eval_lora.py)，搜索 `merge_and_unload`、`norm_stats_path`、`initial_states`、`ACTION_DEBUG`。

### 4.2 LoRA、梯度累积和 checkpoint

LoRA 使用低秩增量更新，常见表达为 W' = W + (alpha/r)BA；原有权重保持冻结，训练低秩参数等 PEFT 可训练参数，而非全参数微调。rank 16 与 alpha 16 使此处缩放系数为1。每次 micro-batch 的 loss 除以8后反传，累积8次梯度才更新参数；日志的 step 对应优化器更新，不是每张图像的 forward 次数。

修改后的训练脚本管理 `resume_step`、按优化器步计数写入指标与保存检查点；仅保存 Adapter、Processor 和动作统计量，避免反复保存完整基座。Warm Start 用 `PeftModel.from_pretrained(..., is_trainable=True)` 恢复 adapter 参数，随后新建 AdamW。未恢复旧 AdamW 的动量、随机状态、dataloader 位置，因此不能称作完整断点续训。

代码：[finetune_lora.py](../upstream_overrides/vla-scripts/finetune_lora.py)，搜索 `resume_adapter_path`、`normalized_loss`、`optimizer.step`、`training_metrics.csv`、`adapter-step`。

### 4.3 训练异常与梯度裁剪实验

D 组在第7501–8000步的均值 loss=2.5102、accuracy=37.63%、L1=0.1040；第8001–8500步变成4.3295、8.20%、0.4761。检查训练脚本发现原始实验没有梯度裁剪；保存检查点部分不包含训练中合并 Adapter 的操作。由此提出梯度更新失稳假设，但并未证实根因。

E 组不覆盖旧脚本，另建 `finetune_lora_clip.py`。核心改动在累积条件通过后、更新之前：

```python
grad_norm = torch.nn.utils.clip_grad_norm_(
    [p for p in vla.parameters() if p.requires_grad],
    max_norm=1.0,
    error_if_nonfinite=True,
)
# 记录裁剪前总范数与当前优化器步到 gradient_norm.csv
optimizer.step()
optimizer.zero_grad(set_to_none=True)
```

全局梯度范数超过1.0时统一缩放各参数的梯度，保留整体梯度方向；不会逐元素截断，也不等于直接限制 AdamW 的参数更新范数。记录函数返回的裁剪前范数，而不是把裁剪后的1.0当作真实梯度。两组共享初始 Adapter、相同主要超参数，但数据顺序与 RNG 未严格匹配，且都重新初始化 AdamW。该实验属于单次配对起点的工程对照，不是多种子严格消融。

代码：[finetune_lora_clip.py](../upstream_overrides/vla-scripts/finetune_lora_clip.py)，搜索 `clip_grad_norm_`、`gradient_norm.csv`。

### 4.4 指标与数据分析

- Train Loss：训练前向输出的 loss；每次记录为8次 micro-batch 的平均值。
- Action Token Accuracy：在动作 token mask 内比较 teacher-forced logits 的 argmax 和标签，先按 micro-batch 计算再平均。不是整条动作序列成功率。
- Action L1：将上述预测动作 token、标签 token 解码到归一化连续动作后计算 L1；这是训练时诊断指标，不是独立验证集误差、末端实际位置误差或优化目标中的额外 L1 项。
- 显存：PyTorch allocator 的 allocated 与 reserved 不同；本项目17 GiB指 peak allocated，而非整张 GPU 的所有显存占用。
- 仿真成功率：环境 success/done 作为标准，按成功 episode 数除以总 episode 数；人工观察抓取接近成功不算成功。
- 近零平移动作：反归一化后模型输出的前三维范数 < 0.01；低末端位移：实际相邻控制步末端位置差的范数 < 0.0001 m；对每个 episode 计算比例，再对9个 episode 等权平均。使用完整本地逐步日志，而不是终端稀疏输出。

分析代码：[analyze.py](../analysis/analyze.py)；明细：[action_steps.csv](../results/tables/action_steps.csv)、[episode_results.csv](../results/tables/episode_results.csv)。

## 5. 可直接核查的量化成果

### 5.1 初始训练趋势

C 组第1–500步与6501–7000步均值对比：loss 2.9189 → 2.4013；accuracy 34.90% → 38.28%；归一化动作 L1 0.15834 → 0.09367（下降约40.8%）。训练指标并不保证闭环任务成功。

### 5.2 两条 Warm Start 分支（各3000步）

| 指标 | 无裁剪 | 有裁剪 | 观测变化 |
|---|---:|---:|---:|
| 平均 Train Loss | 3.205215 | 2.484215 | −22.49% |
| 平均 Action Token Accuracy | 29.481% | 37.622% | +8.14个百分点 |
| 平均 Action L1 | 0.240007 | 0.101892 | −57.55% |
| 8001–8500步平均 loss | 4.3295 | 2.5332 | 裁剪组无同等持续突增 |
| 近零平移动作比例 | 85.56% | 67.49% | −18.06个百分点（按未舍入数据） |
| 低末端位移比例 | 80.96% | 63.38% | −17.58个百分点 |
| 成功 episode | 0/9 | 1/9 | 仅描述性差异 |

有裁剪组的裁剪前范数均值2.6657，中位数2.5938，P95=3.3906，P99=4.0006，最大11.25，3000/3000次范数超过1.0；该阈值每次都触发，不只是少数异常点。该组 peak allocated=16.9870 GiB，peak reserved=24.8574 GiB。无裁剪组没有历史梯度范数，无法验证异常必由梯度过大引起。

证据：[训练均值](../results/tables/warmstart_means.csv)、[500步分组](../results/tables/warmstart_500step_means.csv)、[范数统计](../results/tables/gradient_summary.csv)、[Loss曲线](../results/figures/01_warmstart_train_loss.png)、[L1曲线](../results/figures/03_warmstart_action_l1_loss.png)。

### 5.3 统一评测与失败分析

| 模型 | Task0 | Task1 | Task2 | 总成功率 | 近零平移比例 | 低位移比例 |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0/3 | 0/3 | 0/3 | 0/9 | 0.05% | 0.05% |
| 7k LoRA | 0/3 | 0/3 | 0/3 | 0/9 | 83.18% | 77.27% |
| 10k 无裁剪 | 0/3 | 0/3 | 0/3 | 0/9 | 85.56% | 80.96% |
| 10k 有裁剪 | 0/3 | 1/3 | 0/3 | 1/9 (11.11%) | 67.49% | 63.38% |
| 官方 Spatial | 3/3 | 3/3 | 2/3 | 8/9 (88.89%) | 1.48% | 0.25% |

Task0：抓取盘子与小碗之间的黑碗并放入盘子；Task1：抓取小碗旁的黑碗并放入盘子；Task2：抓取桌面中央的黑碗并放入盘子。

典型失败：原始 Base 持续运动但抖动、姿态扭曲；自主微调多次输出近零平移指令 `[-0.003, -0.001, -0.003]`（显示精度），有的从开始就几乎不动，有的抓取偏差后停滞。梯度裁剪组在 Task1 的第二个初始状态完成抓取放置，其他两个任务仍无成功。官方模型能根据变化的视觉观测继续输出有差异的动作，完成8次；Task2 仍有一次失败。近零动作比例降低不等于机械臂运动质量必然提高，且短成功 episode 与失败超时 episode 的统计区间不同。

证据：[评测汇总](../results/tables/evaluation_summary.csv)、[成功率图](../results/figures/06_success_rate.png)、[低运动行为图](../results/figures/07_low_motion.png)、[视频说明](../assets/README.md)。四模型演示为 Task1/Trial2 匹配案例，不能代替整体结果。

## 6. 核心工程贡献与量化成果

建议项目名称：OpenVLA 单卡 LoRA 微调与训练稳定性优化。技术关键词：VLA、PyTorch、PEFT/LoRA、RLDS、LIBERO、MuJoCo、BF16、梯度累积、Gradient Clipping、闭环评测。

以下归纳主要工程贡献、实验结果及对应实现：

1. 在单张 A100 40GB 上跑通 OpenVLA-7B 推理与 LIBERO-Spatial 闭环仿真，基于 RLDS 数据集开展 BF16 LoRA 微调，配置梯度累积和 Adapter-only checkpoint；训练峰值 allocated 约17 GiB。
2. 针对 Warm Start 中8000步附近损失突增和动作预测退化现象，加入全局梯度裁剪与裁剪前梯度范数监控；同一7k Adapter 起点的两组3000步实验中，平均训练 loss 降低22.49%、归一化动作 L1 降低57.55%、动作 token 准确率提升8.14个百分点。
3. 构建支持 Adapter 合并、反归一化和逐步动作/末端位移记录的 LIBERO 评测流程，完成5组模型45次小规模仿真对照；近零平移动作比例从85.56%降至67.49%，自主微调裁剪组成功1/9，官方参考成功8/9。

不要把官方的88.89%写成自主训练成果；不要把0/9到1/9写成显著提升、把训练 L1 写成物理定位误差或测试集精度；不要声称完全消除停滞、完整恢复训练状态、从零实现架构、真实机器人部署或实现官方级别性能。不要声称17 GiB是全系统显存，或者把全部分析及展示制作工作说成未经辅助独立完成。没有精确日期的经历、未完成的额外实验、未测得的训练时长和参数总量不应补造。

## 7. 关键技术问题与复盘要点

| 技术问题 | 原理、实现与证据 |
|---|---|
| OpenVLA 如何从图像和文本输出动作？ | 视觉语言模型、动作 token、自回归解码、动作反归一化、夹爪映射、下一观测闭环；查评测脚本和上游实现 |
| 为什么选择 LoRA？ | 算力有限，低秩增量训练和 Adapter-only 存储；没有全参微调对照，不能宣称测得节省比例 |
| batch=1 为什么 effective batch=8？ | loss/8 反传8次再更新；不等同于所有随机操作严格一致的真实 batch=8 |
| Warm Start 和 resume 有何区别？ | 加载训练权重但 AdamW/数据流/RNG 重启；7000是步号偏移，额外实际3000步 |
| 梯度裁剪加在哪里？ | 累积完成后、AdamW 前；全局范数缩放，记录裁剪前范数，非有限保护 |
| 如何定位8000步问题？ | 500步分段统计与训练脚本检查；提出梯度失稳假设，通过共同起点对照验证观察到的稳定性差异，不宣称根因已证实 |
| 为什么100%都触发裁剪？ | 实测最小范数1.640625也超过1.0；阈值并非最优，AdamW 下也不等同于简单降低学习率 |
| 为什么 Loss 下降但成功率仍很低？ | teacher-forced训练指标与闭环动作质量不同；误差累积、场景分布、近零动作等是候选因素，未逐项证明 |
| 如何排查机械臂不动？ | 比较 model action / executed action / eef_delta / move_norm，发现大量近零平移输出，而非明确非零指令普遍无法执行；结合官方权重成功案例 |
| 为什么官方模型效果更好？ | 官方训练预算与配方并非同一受控条件，训练规模、数据和实现都可能影响；本项目不能量化每个因素的贡献 |
| 45次是如何保证公平的？ | 同前三任务、初始状态编号、seed7、评测脚本、crop和控制步上限；基座使用 Spatial stats，自主 Adapter 使用其 stats；不等于证明完全确定性 |
| 下一步怎么改进？ | 多随机种子、独立验证集、训练/推理预处理与动作分布核对、不同阈值/LR对照、固定时间窗口失败分析、更完整的任务评测；这些尚未执行 |

## 8. 证据索引、复现边界与保存建议

- [原始数据及代码导出](../data/openvla_analysis.zip)：所有量化结果的历史依据。
- [训练/评测代码快照](../upstream_overrides/)：保存实际修改后的源码，而非从实验结果反推的伪代码。
- [CPU 分析脚本](../analysis/analyze.py)：输入归档 ZIP 后重建图表和统计；无需权重和 GPU。
- [结果表](../results/tables/) 与 [实验图](../results/figures/)：引用结果前可按原始数据再次核验。
- [演示素材](../assets/)：成功、失败均保留，注意所选案例不代表总体。
- [复现指南](reproduce.md) 与 [来源记录](provenance.md)：精确 OpenVLA HEAD 已补齐，LIBERO/完整环境/权重及数据 revision 仍缺；未验证全新环境端到端训练。

本仓库不包含真实模型权重、训练数据集或 Python 虚拟环境。建议另行保留原服务器的7k和两组10k Adapter、各自 Processor、dataset_statistics.json、环境信息与原始日志。若后续要发布公开仓库，需核对上游许可证及模型、数据、仿真视频的再分发条款，审查是否有私人路径或凭据。将本档案和完整仓库压缩包一并保留，后续回顾和总结项目时，以此处的事实及证据为准。
