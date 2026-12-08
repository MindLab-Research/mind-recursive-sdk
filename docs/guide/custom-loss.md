# 自定义 loss 与 DPO

安装可选依赖：

```bash
pip install 'mind-recursive[custom-loss]'
```

`trainer.forward_backward_custom(data, loss_fn)` 在客户端执行 Python 回调，
复用现有训练端点完成模型的前向和反向。不需要上传 Python 函数，也不使用
`forward_backward(..., loss_fn="custom")`。`mind_recursive.tinker.TrainingClient`
是同一个实现。

## 回调契约

```python
def loss_fn(data, logprobs_list):
    # data：本次完整样本列表，包含原始 loss_fn_inputs 的所有字段
    # logprobs_list[i]：第 i 条样本的目标 token logprob
    # shape [L_i]，CPU float32 Tensor，requires_grad=True
    loss = sum(lp.square().sum() for lp in logprobs_list)
    return loss, {"my_loss": loss.detach().item()}

out = trainer.forward_backward_custom(batch, loss_fn).result()
trainer.optim_step().result()
```

- 每条样本必须有 `int64` 的一维 `target_tokens`，shape `[L_i]`，按下一个 token
  预测位置对齐。当前自定义接口不接受 `[L_i, K]` 的多目标输入。
- 回调获得的是目标 token 的 logprob，不是 `[L_i, V]` 的完整词表分数。
- 返回 `(loss, metrics)`。`loss` 必须是有限、可求导的浮点标量 Tensor，shape `[]`；
  `metrics` 是字符串到有限数字的字典，可以为 `{}`。
- 由回调决定 mask 和 sum/mean。原始 `weights` 不会自动乘到自定义 loss 上。
  需要 mask 时，从 `data[i].loss_fn_inputs["weights"].to_numpy()` 取出，再转换为
  与 logprob 相同 dtype/device 的 Tensor。
- 回调不能修改样本、调用这个 trainer 的训练方法，或通过其他句柄更新同一模型。
  不能用 `.item()`、NumPy 或 `detach()` 断开训练 loss 的计算图；统计指标可以这样取值。
- 回调只依赖部分样本时，其他样本的导数为零；完全不依赖提供的 logprob 会报错。

## 执行顺序与归一化

1. SDK 用 `cross_entropy` 的 forward-only 模式取得完整 batch 的 logprob。
   只有目标和前向权重发送给服务器，回调的辅助字段保留在客户端。
2. 客户端执行回调并求 `g = d(loss)/d(logprob)`。
3. SDK 用 `importance_sampling` 传递梯度：采样 logprob 设为第一次前向结果，
   使用非负权重且整个 batch 权重和为 1，`advantages = -g / weights`。
   在参数与前向行为一致时，概率比为 1，得到回调指定的参数梯度。
4. 用户单独执行 `optim_step`。

非负、单位总和的权重使 MinT 的权重质量归一化不会随正负导数抵消而改变。
归一化按完整 batch 计算，再按服务端预算分批；回调始终看到完整 batch，偏好对
即使分在不同的 HTTP 请求里也可以一起计算。

同步方法在第一次前向和回调完成、反向请求全部提交后返回 Future。
`await trainer.forward_backward_custom_async(data, loss_fn)` 使用原生异步传输，
直接返回完整结果。准备过程中，同一 trainer 上的其他训练请求会被拒绝，避免更新
发生在两次前向之间。其他进程或句柄也必须保证同一模型的参数不被修改。

每次 optimizer 更新使用一次自定义调用。每次调用权重质量为 1，如果累计多个自定义
调用再更新，MinT 会平均这些调用的梯度；不要与普通训练请求混合累计后假设仍是原来的目标。

`out.metrics["loss:sum"]`、`out.metrics["loss:mean"]` 和 `out.loss` 都表示回调返回的
那个标量；如何平均由回调决定。服务端代理目标保留为 `surrogate_loss:sum`。
前向或回调校验失败时不提交反向。反向失败或被取消可能留下部分梯度，需要从保存的
checkpoint 创建新 trainer 后继续。

## DPO 放在配方中

[05_dpo.py](../../recipes/05_dpo.py) 实现一对一对的偏好训练：

```text
[chosen_0, rejected_0, chosen_1, rejected_1, ...]
                  ↓
forward_backward_custom(batch, dpo_loss)
                  ↓
             optim_step()
```

配方在任何参数更新前，用初始 policy 给数据打分并缓存，作为冻结参考模型的分数。
每条回答按答案 mask 求 logprob 的和，然后计算：

```python
margin = beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected))
loss = -torch.nn.functional.logsigmoid(margin).mean()
```

`mean()` 按偏好对平均，不按 token 长度平均。SDK 新增的是通用的自定义 loss 方法，
不是 DPO 专用 API，也不要求后端增加 `"dpo"` loss 名称。

```bash
pip install 'mind-recursive[recipes,custom-loss]'
python recipes/05_dpo.py
```

先修改脚本的 `CONFIG`。JSONL 每行提供 `prompt` 消息列表和 `chosen`、`rejected`
两个答案字符串；`data=None` 时使用脚本内的一对演示数据。参考分数、监督 mask、
当前模型的 token 对齐必须一致。

Tinker 和 Fireworks 的 DPO 配方同样通过 Python DPO 回调调用 `forward_backward_custom`：
[Tinker 配方](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/preference/train_dpo.py)、
[Fireworks 配方](https://github.com/fw-ai-external/cookbook/blob/main/training/recipes/dpo_loop.py)。
