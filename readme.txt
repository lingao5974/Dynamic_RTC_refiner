1.现在架构去除夹爪实时修正模块的训练代码和推理代码，另外无关代码能不要的也不要了
2.后续触觉信息和action.state等都使用current_subframe=0来实现,其余信息都不要了，dataloader也不要采集current_subframe=1和2的信息
3.为了提高推理效率，tactile的encoder使用pi MEM那种将历史帧合并成一帧图像的做法
4.模型预测的动作还是30帧。
5.为了实现实时修正功能，我计划将架构修改为这样：
    以第30帧的image为例，随机采样index，假设从第五帧开始的index矩阵为[0,0,0,0,1,0,0,0,0.....],将第30.31.32.33.34.35(具体帧数和pi MEM论文保持一致),将index矩阵分别通过3个FC，分别加到action,state,触觉信息的特征，（action比较难理解，我思考不明白了，你帮我梳理一下加上），训练的loss计算30帧的loss,没有index之前之后的区别
6.我最后想实现的功能是这样，以推理的视角来说：
 我现在推理一次，vlm,tactile,action_expert，推理耗时为120ms，Index为0
 实时推理，vlm信息不变，执行到index=6，输入新的触觉信息经过tactile,action_expert使用上次的vlm和新的tactile,这样的话，就能实现较少的推理时间更新未来的action

7.训练的时候，vlm,tactile,action_expert都要训练，但是index要随机生成，但是index生成要比较均匀，推理的代码包保存vlm的特征，这个可能比较难实现

8.归一化代码检查是否需要更新
9.之前的模型模块，能复用的尽量复用