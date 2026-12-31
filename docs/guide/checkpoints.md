# Checkpoint 与续训

## 向 0.4.0 迁移计划

当前仍可调用以下六个方法。0.4.0 计划只保留一个从检查点创建训练器的入口
`sc.create_trainer_from_state`。推荐使用该方法及异步版本 `await sc.create_trainer_from_state_async(path)`。

| 现有方法 | 当前行为 | 当前提示 | 0.4.0 计划 |
|---|---|---|---|
| `trainer.load_state` | 原地加载权重，保留当前优化器 | 已弃用 | 移除 |
| `trainer.load_weights` | 原地加载，默认恢复优化器 | 已弃用 | 移除 |
| `trainer.load_state_with_optimizer` | 原地恢复权重和优化器 | 已弃用 | 移除 |
| `sc.create_training_client_from_state` | 新建训练器，初始化新优化器 | 即将变更 | 移除 |
| `sc.create_training_client_from_state_with_optimizer` | 新建训练器，恢复优化器 | 即将变更 | 移除 |
| `sc.create_lora_trainer_from_state` | 新建 LoRA 训练器，可指定 LoRA 配置 | 即将变更 | 移除 |

原地加载会发出 `DeprecationWarning`，创建方法会发出 `FutureWarning`。
从原地加载迁移时，请使用返回的新训练器。新训练器有独立的 `model_id`，
不会保留旧训练器内存中的优化器状态。

## 两种保存

`LoraTrainer` 有两个公开的保存方法：

| 方法 | 保存内容 | 路径 | 用途 |
|---|---|---|---|
| `save_weights_only(name)` | 只有 LoRA 权重 | `mint://.../adapters/...` | 采样、部署 |
| `save_state(name)` | 权重 + 优化器状态 | `mint://.../checkpoints/...` | 续训 |

```python
weights_path = trainer.save_weights_only("step-100").result()
state_path = trainer.save_state("step-100").result()
```

两者的返回值都是 `APIFuture[str]`，`.result()` 得到路径。

## checkpoint 会过期

`save_state` 默认在请求里带 `ttl_seconds=259200`（72 小时），所以 state path 默认
只有三天可用。要留更久就自己传：

```python
# 默认 72 小时
state = trainer.save_state("step-500").result()

# 自己定
state = trainer.save_state("step-500", ttl_seconds=86400 * 30).result()

# 不发这个字段
state = trainer.save_state("step-500", ttl_seconds=None).result()
```

`save_weights_only` 默认不带 `ttl_seconds`：这是留给长期保留的权重，需要按 TTL
回收时自己传。

SDK 登记产物时会把 `ttl_seconds` 一起上报，控制台「我的模型 · 训练模型」据此显示过期时间。
过期的产物仍在列表里，标记为「已过期」，不能再部署或作为基础模型。

命名规则：`name` 必须非空，只能包含 ASCII 字母、数字、`-`、`_`、`.`，且不能是
`.` 或 `..`。SDK 在本地校验，不合法会抛 `ConfigurationError`，不会发请求。

两种保存默认都拒绝覆盖同名产物。服务端在提交时拒绝同名保存，SDK 会抛出
`APIError`（HTTP 422）或其子类 `ConflictError`（HTTP 409）。从 0.3.12 起，
明确被拒的请求不会占用训练序号，可以在同一个 trainer 上换名保存，或显式传
`overwrite=True` 覆盖。若请求超时或已返回 future，请先[确认提交结果](futures-and-errors.md#训练请求的顺序)。

`ephemeral` 前缀留给 SDK 的临时导出：`save_weights_and_get_sampler()` 每次自动命名
`ephemeral-<seq>`（每个 trainer 内递增），并带 24 小时 TTL。因此
`save_weights_only` 不允许用 `ephemeral` 或 `ephemeral-` 开头作名字，SDK 在本地直接
拒绝，抛 `ConfigurationError`。

持久保存和临时导出的区别：

- **持久保存**：`save_weights_only(name)` / `save_state(name)`。必须传 `name`，会登记
  artifact。`save_state` 默认带 72 小时 TTL，`save_weights_only` 默认不带 TTL。
  **想留下的权重只走这条路。**
- **临时导出**：`save_weights_and_get_sampler()`（Tinker 拼法
  `save_weights_and_get_sampling_client()` 是它的真别名）。不接 `name`、不接
  `ttl_seconds`：SDK 自动命名、固定带 24 小时 TTL、不登记 artifact。推理服务要先
  部署这份权重才能采样，所以每步会建一个临时部署，新部署就绪后释放上一个。适合 RL
  每步采样。

要留下权重、同时又要采样，就分两步：

```python
path = trainer.save_weights_only("step-100").result()
sampler = trainer.create_sampler(model_path=path)
```

保存成功后，路径会自动登记为 artifact：`save_weights_only` 登记
`sampler_weights`，`save_state` 登记 `checkpoint`。不需要再调用 `sc.artifact()`。
保存失败不会登记。

## 从 checkpoint 起训

全参和 LoRA 训练都可以从 `save_state` 返回的路径创建新 trainer。根据用途选择其中一种调用。

```python
# 只加载权重，重新初始化优化器
trainer = sc.create_trainer_from_state(state_path)

# 同时恢复权重和优化器，继续上次训练
trainer = sc.create_trainer_from_state(state_path, load_optimizer=True)
```

默认继承 checkpoint 的基座和训练模式。指定兼容目标时可传入 `base_model`。Jev 恢复优化器时，训练进程数（rank 数）要与保存时一致。
调用方需自行记录数据进度。恢复后再次保存时，使用新返回的路径。

### 指定 LoRA 配置

通过 `lora_config` 指定要覆盖的配置。旧 LoRA 接口未指定 `load_optimizer` 时，请传 `load_optimizer=None` 保持服务端默认行为。

```python
trainer = sc.create_trainer_from_state(
    "mint://.../checkpoints/sft-step-500",
    base_model="Qwen/Qwen3.8-27B",
)
```

不会再先随机初始化一份 adapter 再覆盖。

### 参数

| 参数 | 必填 | 说明 |
|---|---|---|
| `path` | 是 | `save_state` 返回的 `checkpoints/...` 路径 |
| `base_model` | 否 | 省略时继承检查点基座，显式指定时使用目标模型 |
| `lora_config.rank` | 否 | 覆盖 checkpoint 的 rank |
| `lora_config.train_mlp` | 否 | 覆盖 MLP 是否参与训练 |
| `lora_config.train_attn` | 否 | 覆盖 attention 是否参与训练 |
| `load_optimizer` | 否 | `None` 使用服务端默认值，默认 `False` 只加载权重，`True` 要求 checkpoint 含优化器 |
| `user_metadata` | 否 | 记录在资源上的标签 |

不传的结构参数不会出现在请求里，由服务端从 checkpoint 解析：

```python
# 只覆盖 rank，其余沿用 checkpoint
trainer = sc.create_trainer_from_state(
    state_path,
    base_model="Qwen/Qwen3.8-27B",
    lora_config={"rank": 16},
)
```

`trainer.lora_config` 只有在 `rank`、`train_mlp`、`train_attn` **三个都显式给出**
时才有值，否则是 `None`。

`get_info()` 也查不到 effective rank：它只反映这次建模请求里显式带上的 LoRA 字段。
续训时不传 `rank`，部分服务端可能返回：

```python
info = trainer.get_info()
info.is_lora    # False
info.lora_rank  # None
```

注意 `is_lora` 这里是 `False` 而不是 `None`——它是个错值，不是缺值。如果你的代码靠
它判断模型是不是 LoRA，会走错分支。

这只影响 `get_info()` 的回读，不影响续训本身。要让这两个字段有意义，续训时显式传
`rank`：

```python
trainer = sc.create_trainer_from_state(
    state_path,
    base_model="Qwen/Qwen3.8-27B",
    lora_config={"rank": 8},  # 必须与 checkpoint 一致，否则是覆盖而不是回读
)
trainer.get_info().lora_rank  # 8
```

显式传 `rank` 是覆盖参数，不是查询参数：传错值会改变这次训练的结构，所以只在你已经
知道 checkpoint 的 rank 时这样做。

### 路径类型

`path` 必须是训练状态（`checkpoints/...`）。`save_weights_only` 产出的
`adapters/...` 不是训练状态，服务端会拒绝。SDK 不检查 `mint://` 前缀或路径形状，
只校验非空字符串；路径能否解析由服务端决定。

### 指定目标基座

默认只传训练检查点路径。需要切换目标时，使用有训练权限的模型名。服务端校验目标权限，训练引擎校验权重兼容性。

```python
trainer = sc.create_trainer_from_state(state_path, base_model=target_model)
```

### 迁移已有代码

`trainer.load_weights`、`load_state` 和 `load_state_with_optimizer` 及其异步版本已弃用。它们会修改当前训练器。
推荐从检查点创建新训练器，后续步骤使用返回的对象。只恢复权重时，新训练器的优化器会重新初始化。

完整例子：

```python
with mr.ServiceClient() as sc:
    # 第一次训练
    first = sc.create_lora_trainer(base_model="Qwen/Qwen3.8-27B", rank=32)
    ...
    state = first.save_state("step-500").result()

with mr.ServiceClient() as sc:
    # 新进程续训：一次提交完成建模型 + 加载
    resumed = sc.create_trainer_from_state(state, load_optimizer=True)
    out = resumed.forward_backward(next_batch).result()
    resumed.optim_step(mr.AdamParams(learning_rate=1e-4)).result()
```

## 相关文档

- [训练](trainer.md)
- [数据与 batch](data.md)
- [上报](reporter.md)：保存成功后的 artifact 自动登记
