# 论文命名候选

## 推荐方案

方法简称：**DTR**

方法全称：**Dynamic Tactile Refiner**

英文论文标题：

```text
DTR: Dynamic Tactile Refiner for Real-Time Chunking in Vision-Language-Action Policies
```

中文标题：

```text
DTR：面向视觉语言动作策略实时动作分块的动态触觉修正方法
```

名称对应以下核心设计：

- **Dynamic**：同一动作 chunk 内，随着新观测动态更新尚未执行的动作后缀。
- **Tactile**：前段去噪关闭触觉，后段去噪融合最新左右触觉。
- **Refiner**：结合 RTC 后缀更新与独立夹爪模块进行动作修正。
- **RTC（Real-Time Chunking）**：执行旧计划的同时，在后台推理更新计划，并在交接时对齐。

## 突出架构的备选方案

英文论文标题：

```text
Dynamic Tactile RTC Refiner: Staged Denoising and Gripper Refinement for Robotic Manipulation
```

中文标题：

```text
动态触觉 RTC 修正器：面向机器人操作的分段去噪与夹爪修正
```

这个标题更直接地突出分段去噪和独立夹爪修正两个模块。

## 建议统一命名

优先推荐第一个方案，方法简称便于在论文正文、结构图和代码中使用。

| 用途 | 建议名称 |
| --- | --- |
| 方法简称 | DTR |
| 方法全称 | Dynamic Tactile Refiner |
| 代码仓库名 | dynamic-tactile-rtc-refiner |

