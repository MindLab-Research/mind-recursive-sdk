# API 参考

> 本次新增 `sc.create_trainer_from_state`。0.4.0 计划移除三个原地加载方法和三个旧续训创建方法。详见[迁移计划](../guide/checkpoints.md)。

公开符号都从 `mind_recursive` 导出。这一页按对象列出签名和返回类型；使用示例见
[guide/](../guide/README.md)。

## 顶层导出

```python
import mind_recursive as mr
mr.ServiceClient
mr.UserClient
mr.LoraTrainer
mr.Sampler
mr.APIFuture

mr.AdamParams
mr.Datum
mr.LoraConfig
mr.ModelInput
mr.ModelInfo
mr.SamplingParams
mr.TensorData
mr.ServerCapabilities
mr.SupportedModel
mr.SampleResponse
mr.SampledSequence
mr.ForwardBackwardOutput
mr.TopkLogprobs
mr.PromptAltTokens
mr.EncodedTextChunk
mr.ImageChunk
mr.DmelChunk
mr.TensorDtype
mr.LossFnType
mr.CustomLossFn
mr.SamplerKind
mr.ClientConfig
mr.Config
```

`from mind_recursive import tinker` 是 Tinker 迁移命名空间，见
[Tinker 迁移](../guide/tinker.md)。

异常也都从这里导出，见 [错误](#错误)。

## UserClient

```python
UserClient(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float = 60.0,
    connect_timeout: float = 30.0,
    max_retries: int = 3,
    trust_env: bool = False,
    config: Config | None = None,
)
```

构造不发请求。

| 方法 | 返回 | 说明 |
|---|---|---|
| `health_check()` | `bool` | training 面健康检查；不抛异常 |
| `get_server_capabilities()` | `ServerCapabilities` | 返回全员开放和当前用户在白名单内的模型，包括训练和采样都关闭的模型。SDK 跳过 disabled=true 的联系销售项。能力字段反映配置，实际请求单独校验权限。未配置价格时 `price` 为 `None`。 |
| `whoami()` | `Account` | 当前 key 的用户、角色与渠道 |
| `close()` | `None` | 关闭连接 |

属性：`config`、`transport`。支持 `with`。

命名空间（走平台入口 `/api/mint/cli/v1`，详见
[数据集、托管训练、部署与推理](../guide/platform.md)）：

| 方法 | 返回 |
|---|---|
| `datasets.upload(file, *, type="sft", dataset_version=None, note=None, idempotency_key=None, wait=True, timeout=600.0, poll_interval=1.0)` | `Dataset` |
| `datasets.wait(dataset_version, *, timeout=600.0, poll_interval=1.0)` | `Dataset` |
| `datasets.list(*, type=None, page=None, page_size=None)` | `Page[Dataset]` |
| `datasets.get(dataset_version, *, owner_uid=None)` | `Dataset` |
| `datasets.rows(dataset_version, *, offset=None, limit=None, owner_uid=None)` | `list` |
| `datasets.validation_report(dataset_version, *, offset=None, limit=None, owner_uid=None)` | `ValidationReport` |
| `datasets.format_requirements(*, type="sft")` | `DatasetFormatRequirements` |
| `datasets.download(dataset_version, destination, *, timeout=600.0)` | `str` |
| `datasets.update_note(dataset_version, note)` | `Dataset` |
| `datasets.delete(dataset_version)` | `None` |
| `training.submit(*, dataset_version=None, base_model=None, config=None, kind="sft", display_name=None, package_version=None, base_artifact_id=None, dataset_owner_uid=None, idempotency_key=None, validate=True)` | `Execution` |
| `training.retry(execution_id, *, config=None, display_name=None, idempotency_key=None, validate=True)` | `Execution` |
| `training.packages(kind=None)` | `list[TrainingPackage]` |
| `training.validate_config(config, *, kind="sft", package_version=None)` | `TrainingPackage \| None` |
| `training.list(*, state=None, updated_since=None, page=None, page_size=None)` | `Page[Execution]` |
| `training.get(execution_id)` | `Execution` |
| `training.wait(execution_id, *, timeout=None, poll_interval=10.0)` | `Execution` |
| `training.cancel(execution_id)` | `Execution` |
| `training.rename(execution_id, display_name)` | `Execution` |
| `training.delete(execution_id)` | `None` |
| `training.progress(execution_id, *, tail=None)` | `list[str]` |
| `training.metrics(execution_id, *, cursor=None, limit=None, keys=None, include_snapshots=False)` | `MetricsPage` |
| `training.iter_metrics(execution_id, *, keys=None, limit=None, include_snapshots=False)` | `Iterator[MetricPoint]` |
| `training.metric_keys(execution_id)` | `list[MetricKey]` |
| `training.result(execution_id)` | `ExecutionResult` |
| `training.events(execution_id, *, page=None, page_size=None)` | `Page[ExecutionEvent]` |
| `artifacts.list(*, page=None, page_size=None, kind=None, source=None, base_model=None, training_id=None, keyword=None)` | `Page[Artifact]` |
| `artifacts.get(artifact_id)` | `Artifact` |
| `artifacts.filters()` | `ArtifactFilters` |
| `artifacts.rename(artifact_id, name)` | `Artifact` |
| `artifacts.delete(artifact_id)` | `None` |
| `deployments.create(*, artifact_id, display_name=None, source=None)` | `Deployment` |
| `deployments.wait(deployment_id, *, until="ready", timeout=1800.0, poll_interval=10.0)` | `Deployment` |
| `deployments.list(*, state=None, page=None, page_size=None)` | `Page[Deployment]` |
| `deployments.get(deployment_id)` / `stop` / `start` / `delete` | `Deployment` |
| `chat.completions.create(*, model, messages, stream=False, timeout=600.0, **params)` | `ResponseObject`，或 `stream=True` 时 `Iterator[ResponseObject]` |

`chat.completions` 走公网推理入口 `{origin}/v1/*`，其余走平台入口。
`ResponseObject` 是 `dict` 子类，支持点号访问。这些命名空间暂时只有同步版本。

## 0.3.13 迁移指南

以下原生入口将在 0.4.0 移除。前三行也适用于 `_async` 版本，旧拼写继续由 [Tinker 兼容层](../guide/tinker.md) 提供。

| 旧入口 | 推荐用法 |
|---|---|
| `sc.create_lora_training_client(...)` | `sc.create_lora_trainer(...)` |
| `sc.create_sampling_client(...)` | `sc.create_sampler(...)`，`base_model` 等参数请用关键字传入 |
| `trainer.save_weights_for_sampler(...)` | `trainer.save_weights_only(...)` |
| `sampler.base_model`、`await sampler.get_base_model_async()` | `sampler.get_base_model()`，读取本地信息，无需等待 |
| `optim_step(adam_params=...)`、`optim_step_async(adam_params=...)` | 参数名改为 `optim_params`，也可直接传位置参数 |

`ServiceClient` 的 `require_session`、`next_model_seq`、`next_sampling_seq`、`resolver`、`async_resolver`、`post_proto`、`post_proto_async` 将转为内部实现。查看会话 ID 请读 `sc.session_id`，序号分配、请求提交和结果轮询由 SDK 处理。

## ServiceClient

```python
ServiceClient(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float = 600.0,
    connect_timeout: float = 30.0,
    stream_read_timeout: float | None = None,
    max_retries: int = 3,
    max_sampling_concurrency: int | None = None,
    heartbeat_seconds: float = 10.0,
    name: str | None = None,
    client_id: str | None = None,
    trust_env: bool = False,
    config: Config | None = None,
    tags: list[str] | None = None,
    user_metadata: dict[str, Any] | None = None,
)
```

构造即创建 session。

| 方法 | 返回 | 说明 |
|---|---|---|
| `create_full_trainer(base_model, *, user_metadata=None)` | `LoraTrainer` | 创建全参训练模型，支持普通 SFT 和 Jev |
| `create_lora_trainer(base_model, rank=32, seed=None, train_mlp=True, train_attn=True, train_unembed=False, user_metadata=None, optimizer=None)` | `LoraTrainer` | 创建训练模型；`optimizer` 只接受 AdamW |
| `create_lora_trainer_from_state(path, *, base_model=None, rank=None, train_mlp=None, train_attn=None, load_optimizer=None, user_metadata=None)` | `LoraTrainer` | 创建模型并加载 checkpoint |
| `create_sampler(model_path=None, *, base_model=None, model_id=None, kind="snapshot", record_stability_info=False, deploy_base_model=None, training_model_id=None)` | `Sampler` | 创建采样客户端；只传 `model_path` 时服务端自动从权重元数据识别基座。`deploy_base_model` 与 `training_model_id` 已废弃，将在 `0.4.0` 移除 |
| `log(message, *, level="info", step=None)` | `None` | 运行日志 |
| `event(type, *, level="info", code=None, message=None, data=None, step=None)` | `None` | 结构化事件 |
| `metric(metrics, *, step, stage=None, total=None, timings=None, counters=None)` | `None` | 逐 step 指标 |
| `artifact(uri, *, type, name=None, version=None, description=None, metadata=None)` | `None` | 登记产物引用 |
| `summary(mapping=None, /, **kwargs)` | `None` | 收尾标量 |
| `require_session()` | `str` | 当前 session id；已关闭时抛 `SessionClosedError` |
| `close(status=None, detail=None)` | 完成态 future-like | 停心跳、结束 session、关闭连接；`status` / `detail` 记入 `session.closing` 事件 |

属性：`session_id`、`name`、`client_id`、`config`、`client_config`、`transport`。

Tinker 拼写：

| 拼写 | 目标 |
|---|---|
| `create_lora_training_client` | `create_lora_trainer`（别名） |
| `create_sampling_client` | `create_sampler`（薄壳，接受上游位置参数） |
| `create_trainer_from_state(path, *, base_model=None, load_optimizer=False, lora_config=None, ...)` | 推荐，默认仅加载权重，传入 `load_optimizer=True` 同时恢复优化器 |
| `create_training_client_from_state` | 从训练检查点加载全参或 LoRA 权重，基座可省略 |
| `create_training_client_from_state_with_optimizer` | 从训练检查点恢复权重和优化器，基座可省略 |
| `get_server_capabilities_async` | 原生 `ServiceClient` 直接提供 |

兼容命名空间 `mind_recursive.tinker.ServiceClient` 额外提供同步 `get_server_capabilities()`，
原生 `ServiceClient` 只提供 async 版。

## LoraTrainer

由 `ServiceClient` 创建，不直接构造。

**0.4.0 接口迁移：**原生 `LoraTrainer.create_sampler` 及异步版本将移除，请改用 `ServiceClient.create_sampler`；原生训练器的 `create_sampling_client`、`save_weights_and_get_sampling_client` 及异步版本将移出原生命名空间，继续由 `mind_recursive.tinker.TrainingClient` 提供。`save_weights_and_get_sampler` 保留。当前 0.3.x 保持这些方法的行为。

| 方法 | 返回 | 说明 |
|---|---|---|
| `forward_backward(data, loss_fn="cross_entropy", loss_fn_config=None, *, forward_only=False)` | `APIFuture[ForwardBackwardOutput]` | 前向 + 反向 |
| `forward(data, loss_fn="cross_entropy", loss_fn_config=None)` | `APIFuture[ForwardBackwardOutput]` | Tinker 拼写；`forward_only=True` |
| `forward_backward_custom(data, loss_fn)` | `APIFuture[ForwardBackwardOutput]` | 本地回调计算自定义 loss；先等待前向与回调，再返回反向请求的 future |
| `await forward_backward_custom_async(data, loss_fn)` | `ForwardBackwardOutput` | 原生 async，等待完整自定义 loss 操作 |
| `optim_step(optim_params=None, *, adam_params=None)` | `APIFuture[dict[str, Any]]` | 应用梯度；只接受 `AdamParams` |
| `save_weights_only(name, ttl_seconds=None, user_metadata=None, *, overwrite=False)` | `APIFuture[str]` | 持久保存权重到 `adapters/`；默认不带 TTL；`ephemeral` 前缀保留给临时导出 |
| `save_state(name, ttl_seconds=None, overwrite=False, user_metadata=None)` | `APIFuture[str]` | 保存权重 + 优化器到 `checkpoints/`；默认带 72h TTL |
| `load_weights(path, *, optimizer=True)` | `APIFuture[dict[str, Any]]` | 已弃用，向当前模型加载权重 |
| `load_state(path)` | `APIFuture[dict[str, Any]]` | 只加载权重 |
| `load_state_with_optimizer(path)` | `APIFuture[dict[str, Any]]` | 加载权重 + 优化器 |
| `get_info()` | `ModelInfo` | 服务端模型记录；同步 |
| `create_sampler(*, model_path=None, kind="snapshot", record_stability_info=False)` | `Sampler` | 从当前模型创建 sampler |
| `save_weights_and_get_sampler(*, record_stability_info=False, kind="snapshot")` | `Sampler` | 临时导出权重并创建 sampler；自动命名 `ephemeral-<seq>`（每个 trainer 内递增）、固定 24h TTL、不登记 artifact。不接 `name`／`ttl_seconds` |
| `create_sampling_client(model_path=None, retry_config=None, record_stability_info=False, *, kind="snapshot")` | `Sampler` | Tinker 薄壳；`retry_config` 会被拒绝 |
| `save_weights_and_get_sampling_client` | `Sampler` | Tinker 拼法，`save_weights_and_get_sampler` 的真别名（同一个函数对象） |
| `result()` | `LoraTrainer` | 兼容壳，返回自身 |

属性：`model_id`、`base_model`、`lora_config`、`session_id`。

自定义 loss 的回调契约、PyTorch 可选依赖和 DPO 配方见
[自定义 loss 与 DPO](../guide/custom-loss.md)。

Tinker 别名：

| 别名 | 目标 |
|---|---|
| `save_weights_for_sampler` | `save_weights_only` |

## Sampler

由 `ServiceClient` 或 `LoraTrainer` 创建。

```python
sample_stream(
    prompt,
    num_samples=1,
    sampling_params=None,
    *,
    topk_prompt_logprobs=0,
    topk_sample_logprobs=0,
    target_prompt_logprobs=None,
) -> Generator[SampleStreamEvent, None, None]
```

`sample_stream_async()` 参数相同，直接用 `async for` 迭代。请求的输入分数只在首个事件返回，输出 Top-K 随各序列的新增 token 返回。示例见[流式候选分数](../guide/sampler.md#流式候选分数)。

```python
sample(
    prompt,
    num_samples=1,
    sampling_params=None,
    include_prompt_logprobs=None,
    topk_prompt_logprobs=0,
    topk_sample_logprobs=0,
    target_prompt_logprobs=None,
    prompt_alt_tokens_k=0,
    prompt_logprobs_last_n=None,
    *,
    seq_id=None,
    prompt_logprobs=False,
    record_stability_info=False,
) -> APIFuture[SampleResponse]
```

`include_prompt_logprobs` 是 Tinker 拼写，和 `prompt_logprobs` 二选一；两者冲突时本地报错。

| 方法 | 返回 | 说明 |
|---|---|---|
| `compute_logprobs(prompt, prompt_logprobs_last_n=None)` | `APIFuture[list[float] \| None]` | 一次 `sample` 薄壳，返回 prompt logprobs |
| `get_base_model()` | `str \| None` | 返回 SDK 已知的基座模型名，未知时为 `None` |
| `result()` | `Sampler` | 兼容壳，返回自身 |

属性：`sampling_session_id`、`base_model`、`model_path`、`kind`。

## APIFuture

```python
APIFuture[T]
```

| 成员 | 说明 |
|---|---|
| `request_id: str` | 服务端请求 id |
| `done() -> bool` | 是否已解析 |
| `result(timeout: float | None = None) -> T` | 阻塞取结果；结果缓存 |

超时抛 `FutureTimeoutError`，服务端请求仍在继续。

## 异步方法

同步方法 `foo(...)` 都有对应的 `await client.foo_async(...)`；语义、请求体和错误完全相同，
区别只在等待方式。完整清单见 [异步调用](../guide/async.md)。`APIFuture` 仍是同步方法的返回值；
`*_async` 直接返回最终结果。

## 数据类型

### Datum

```python
Datum(
    model_input: ModelInput,
    loss_fn_inputs: Mapping[str, TensorData] = {},
)
```

frozen。`loss_fn_inputs` 的值可以是 `TensorData`、numpy 数组或 list，构造时自动转换。

```python
Datum.from_tokens(
    tokens,
    *,
    weights=None,
    target_tokens=None,
) -> Datum
```

`weights` 默认全 1，`target_tokens` 默认左移一位。

### ModelInput

```python
ModelInput(chunks: list[ModelInputChunk] = [])
ModelInput.from_ints(tokens) -> ModelInput
ModelInput.empty() -> ModelInput
```

方法：`append_int(token)`、`to_ints()`、`length`、`len()`。

### TensorData

```python
TensorData(
    data: np.ndarray,
    dtype: "float32" | "int64" = "float32",
    shape: list[int] | None = None,
    sparse_crow_indices: list[int] | None = None,
    sparse_col_indices: list[int] | None = None,
)
```

方法：`from_numpy(arr)`、`to_numpy()`、`tolist()`、`to_wire()`、`is_sparse`。

### AdamParams

```python
AdamParams(
    learning_rate=1e-4,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
    weight_decay=0.0,
    grad_clip_norm=0.0,
)
```

参数范围遵循 `torch.optim.AdamW`：全部字段须为有限实数，且 `learning_rate >= 0`、`0 <= beta1 < 1`、`0 <= beta2 < 1`、`eps >= 0`、`weight_decay >= 0`；`grad_clip_norm <= 0` 表示禁用梯度裁剪。

### LoraConfig

```python
LoraConfig(
    rank=32,
    seed=None,
    train_unembed=False,
    train_mlp=True,
    train_attn=True,
)
```

### SamplingParams

```python
SamplingParams(
    max_tokens=512,
    temperature=1.0,
    top_p=1.0,
    top_k=None,
    seed=None,
    stop=None,
    stop_tokens=None,
)
```

`stop` 和 `stop_tokens` 只能给一个。

### 返回类型

| 类型 | 主要字段 |
|---|---|
| `ForwardBackwardOutput` | `metrics`、`loss`、`num_tokens`、`loss_fn_outputs`、`loss_fn_output_type` |
| `SampleStreamEvent` | `type`、`index`、`offset`、`tokens`、`logprobs`、`topk_logprobs`、`topk_prompt_logprobs`、`target_prompt_logprobs`、`stop_reason`、`request_id` |
| `SampleResponse` | `sequences`、`prompt_logprobs`、`prompt_cache_hit_tokens`、`topk_prompt_logprobs`、`target_prompt_logprobs`、`prompt_alt_tokens` |
| `SampledSequence` | `tokens`、`logprobs`、`topk_logprobs`、`stop_reason`、`sequence_id` |
| `TopkLogprobs` | `token_ids`、`logprobs`、`k`、`length`；方法 `row(i)`、`to_rows()` |
| `PromptAltTokens` | `tokens`、`logprobs` |
| `ModelInfo` | `model_id`、`model_name`、`is_lora`、`lora_rank`、`optimizer_config`、`model_data`、`extra` |
| `ServerCapabilities` | `supported_models`；方法 `names()`、`find(name)` |
| `SupportedModel` | `model_name`、`max_context_length`、`trainable`、`sampleable`、`supports_full_finetuning`、`price` |
| `ModelPrice` | `currency` 和每百万 token 的目录单价（Decimal）：`train_price`、`sample_price`、`prefill_price`、`prefill_cached_price` |

### 其它类型

| 类型 | 说明 |
|---|---|
| `EncodedTextChunk(tokens)` | 文本 token chunk |
| `ImageChunk(data, format, expected_tokens=None)` | 内联图片 |
| `DmelChunk(dmel)` | 序列化音频 |
| `ClientConfig` | `client/config` 协商结果 |
| `LossFnType` | loss 名称的 `Literal` |
| `SamplerKind` | `Literal["snapshot", "inflight"]` |
| `TensorDtype` | `Literal["float32", "int64"]` |

## 错误

```text
MindRecursiveError
├── ConfigurationError
├── APIError
│   ├── APIConnectionError
│   │   └── APITimeoutError
│   ├── AuthenticationError
│   ├── PermissionDeniedError
│   ├── NotFoundError
│   ├── BadRequestError
│   │   └── TrainingConfigError
│   ├── ConflictError
│   ├── GoneError
│   ├── PayloadTooLargeError
│   ├── RateLimitError
│   └── ServerError
├── RequestFailedError
│   └── PartialSamplingError
├── FutureTimeoutError
└── SessionClosedError
```

`APIError` 属性：`status`、`category`、`path`、`body`、`retryable`。
`RequestFailedError` 提供 `error`、`category`、`request_id` 与可选整数 `code`。旧服务未提供业务码时，`code` 为 `None`。

`PartialSamplingError` 提供 `num_samples`、`partial_response`、`successful_indices` 与 `failures`。
成功下标按 `partial_response.sequences` 的顺序排列，失败下标映射到原始异常。
详见[多样本与部分失败](../guide/sampler.md#多样本与部分失败)。

`UserClient.deployments.create/start` 的提交拒绝抛出 `APIError`。同步和异步 `create_sampler` 的部署拒绝通过 future 抛出 `RequestFailedError`。两者均可检查 `.code`。以下两种情况都会结束本次提交，提示「当前模型暂时无法部署，请联系销售。」请在配置变更后再提交。

| code | 含义 | future category |
|---|---|---|
| 170064 | 未登记的基座模型 | user |
| 170065 | 当前没有匹配的启用集群 | server |
`FutureTimeoutError` 属性：`request_id`、`timeout`、`queue_state`。
`TrainingConfigError` 属性：`problems`（逐条问题）、`accepted_fields`（算法包接受的字段）、`package_version`；
托管训练 `config` 与算法包 schema 不符时抛出（本地预检或服务端 code 120053）。
`TrainingPackage` 字段：`kind`、`package_version`、`channel`、`config_schema`；属性 `fields` 是可用字段名。

## 相关文档

- [Future 与错误](../guide/futures-and-errors.md)
- [ServiceClient](../guide/service-client.md)
- [训练](../guide/trainer.md)
- [采样](../guide/sampler.md)
