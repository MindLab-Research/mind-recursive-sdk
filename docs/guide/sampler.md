# 采样：Sampler

`Sampler` 做 token 级采样：token id 进，token id + logprob 出。

## 创建

### 从 ServiceClient

采基座模型或一份已保存的权重，二选一：

```python
# 采基座
sampler = sc.create_sampler(base_model="Qwen/Qwen3.8-27B")

# 采保存下来的权重：要带上训练时的 base_model
sampler = sc.create_sampler(
    model_path="mint://.../adapters/step-100", base_model="Qwen/Qwen3.8-27B"
)
```

两条路径在服务端都会先在推理平台上新建一个部署：基座采样不再复用已有的公开部署，
训练权重则要加载到指定基座上。因此 `base_model` 传的是**基座名字**（如
`Qwen/Qwen3.8-27B`），不是推理平台上的部署 ID；基座采样也要等部署就绪，通常几十秒。

采训练权重时，`model_path` 必须和 `base_model` 一起传；只传 `model_path` 会返回 400。
从 trainer 创建（下一节）会自动带上，推荐用那种写法。

### 从 LoraTrainer

```python
# 临时导出再采：SDK 自动命名 ephemeral-<seq>（每个 trainer 内递增）、24 小时后过期、不登记 artifact
sampler = trainer.save_weights_and_get_sampler()

# 要留下这份权重：自己存，再开 sampler
path = trainer.save_weights_only("step-100").result()
sampler = trainer.create_sampler(model_path=path)

# 不保存，跟随当前训练权重
sampler = trainer.create_sampler(kind="inflight")
```

`save_weights_and_get_sampler()` 不接 `name` 也不接 `ttl_seconds`：它存的是一份用完
就扔的导出。**想留下的权重走 `save_weights_only(name)`**，再用 `create_sampler`。

`kind` 决定采哪份权重：

| kind | 采什么 | 典型用途 |
|---|---|---|
| `"snapshot"`（默认） | `base_model` 或 `model_path` 指向的固定权重 | 评测、benchmark |
| `"inflight"` | 训练模型的当前权重，随 `optim_step` 变化 | on-policy RL，不必每步存 checkpoint |

`"inflight"` 只能从 trainer 创建，因为它需要 `model_id`；它不接受 `base_model` 或
`model_path`。

**本版本服务端还不支持 `"inflight"`**，创建时返回 400
（`inflight sampling is not supported yet`）：推理平台目前只能采已部署的 checkpoint。
on-policy RL 先用 `save_weights_and_get_sampler()`，每步存一份再采。

## 流式采样

`ServiceClient(stream_read_timeout=180)` 设置流式采样每次等待读取数据的超时，包含首次响应。若省略该参数，默认取 `min(timeout, 180)`。收到采样数据或 Relay 转发的 Fleet 心跳都会重新计时。心跳不会产生采样事件，也不能说明模型生成了新 token。普通 `sample()` 和 `sample_async()` 沿用原有超时。流中断时 SDK 不自动重发请求，以免重复生成。

用 `sample_stream()` 同步迭代，或用 `sample_stream_async()` 异步迭代。两者都接收纯文本 `ModelInput` 或 token ID 列表。SDK 使用创建 sampler 时返回的模型绑定，旧 sampler 缺少 `fleet_model_id` 时需要重新创建。

```python
from contextlib import aclosing
from mind_recursive import SamplingParams

async def rollout(sampler, prompt_ids):
    tokens = [[], []]
    logprobs = [[], []]
    stream = sampler.sample_stream_async(
        prompt_ids, num_samples=2, sampling_params=SamplingParams(max_tokens=512)
    )
    async with aclosing(stream):
        async for event in stream:
            if event.type == "delta":
                tokens[event.index].extend(event.tokens)
                logprobs[event.index].extend(event.logprobs)
    return tokens, logprobs
```

多条序列可能交错返回。`delta` 只含新增 token 和对应的 logprob，`offset` 是该序列此前已生成的 token 数。每条序列有一条 `finish` 事件，`stop_reason` 为 `stop` 或 `length`。

等迭代正常结束后再使用整批结果。上游报错、分数错位、缺少结束标记或断流会抛出 `APIError`，SDK 不自动重采。提前退出时用 `close()` 或 `aclose()` 释放连接。

### 流式候选分数

`sample_stream()` 和 `sample_stream_async()` 均接受以下三个关键字参数。可单独使用或组合使用，默认都关闭。

| 参数 | 事件字段 | 返回时机 |
|---|---|---|
| `topk_prompt_logprobs` | `event.topk_prompt_logprobs` | 整个请求的第一个事件，覆盖所有输入位置。位置 0 没有前文，沿用 `sample()` 的占位值 |
| `topk_sample_logprobs` | `event.topk_logprobs` | 每个 `delta`，第 i 行对应 `event.tokens[i]`，在该序列中的位置为 `event.offset + i` |
| `target_prompt_logprobs` | `event.target_prompt_logprobs` | 整个请求的第一个事件，返回与输入张量布局相同的 float32 分数 |

多条序列共享同一份输入分数，首个事件的 `index` 可能不为 0。输入和输出可选不同的 K。指定 token 打分使用形状为 `[len(prompt) - 1, K]` 的 int64 稠密或 CSR 张量，第 i 行对应输入位置 i+1。`-1` 表示跳过，对应分数填 0。后端会在每个输入位置对所有去重后的候选打分，长输入应控制不同候选的数量。

```python
from mind_recursive import SamplingParams, TensorData

targets = TensorData([[10, 17], [-1, 16], [28, 105]], dtype="int64")
for event in sampler.sample_stream(
    [16, 10, 16, 28],
    sampling_params=SamplingParams(max_tokens=8),
    topk_prompt_logprobs=2,
    topk_sample_logprobs=5,
    target_prompt_logprobs=targets,
):
    if event.topk_prompt_logprobs is not None:
        print(event.topk_prompt_logprobs.to_rows()[1:])
    if event.target_prompt_logprobs is not None:
        print(event.target_prompt_logprobs.tolist())
    if event.type == "delta":
        print(event.index, event.offset, event.tokens, event.topk_logprobs.to_rows())
```

需要多模态输入、`prompt_logprobs`、`prompt_alt_tokens_k` 或稳定性记录时，请使用 `sample()` 或 `sample_async()`。

## sample

```python
resp = sampler.sample(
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
).result()
```

`prompt` 可以是 `ModelInput`，也可以是 token id 列表。

| 参数 | 说明 |
|---|---|
| `num_samples` | 采样几条 continuation，至少 1 |
| `sampling_params` | 解码参数；不传用默认值 |
| `include_prompt_logprobs` | Tinker 拼写，等价于 `prompt_logprobs`；两者冲突时本地报错 |
| `seq_id` | 本轮在 sampling session 内的序号；多轮采样时每轮给不同值 |
| `prompt_logprobs` | 额外返回 prompt 逐 token 的 logprob |
| `prompt_logprobs_last_n` | 只给最后 N 个 prompt token 打分；自动开启 `prompt_logprobs` 的前置校验 |
| `topk_prompt_logprobs` | 每个 prompt 位置返回 top-k |
| `topk_sample_logprobs` | 每个采样位置返回 top-k |
| `target_prompt_logprobs` | 给指定 token、指定 prompt 位置打分 |
| `prompt_alt_tokens_k` | 每个 prompt 位置额外抽 k 个候选 token |
| `record_stability_info` | 让服务端记录逐序列稳定性信息，供 `stable_reinforce` 使用 |

### 本地校验

以下组合在发请求前就会报 `ValueError`：

- `num_samples < 1`；
- `prompt_logprobs_last_n` 没配 `prompt_logprobs=True`；
- `prompt_logprobs_last_n < 1`，或超过 `len(prompt) - 1`；
- `topk_prompt_logprobs` / `topk_sample_logprobs` / `prompt_alt_tokens_k` 为负；
- `seq_id < 0`；
- `include_prompt_logprobs=False` 与 `prompt_logprobs=True` 冲突。

### compute_logprobs

Tinker 风格的 prompt 打分入口，内部就是一次 `max_tokens=1`、开启 prompt
logprobs 的 `sample`，不发额外请求：

```python
logprobs = sampler.compute_logprobs(prompt).result()
logprobs = sampler.compute_logprobs(prompt, prompt_logprobs_last_n=8).result()
```

## 返回

```python
resp = sampler.sample(tokens, num_samples=4).result()

resp.sequences                   # list[SampledSequence]
resp.prompt_cache_hit_tokens
```

每条序列：

```python
seq = resp.sequences[0]
seq.tokens          # list[int]
seq.logprobs        # list[float] | None，按 token 对齐
seq.topk_logprobs   # TopkLogprobs | None
seq.stop_reason     # "stop" | "length"
seq.sequence_id
len(seq)
```

`SampleResponse` 的其它字段只有在请求里显式要求时才有值：

| 字段 | 要求 |
|---|---|
| `prompt_logprobs` | `prompt_logprobs=True` |
| `topk_prompt_logprobs` | `topk_prompt_logprobs=k` |
| `target_prompt_logprobs` | `target_prompt_logprobs=...` |
| `prompt_alt_tokens` | `prompt_alt_tokens_k=k` |

## 采样并发

默认情况下，`ServiceClient(max_sampling_concurrency=None)` 不额外限制采样并发。
实际吞吐仍受 HTTP 连接池和服务端配额等因素影响。

如需限制并发，可以在创建客户端时传入正整数，例如 `mr.ServiceClient(max_sampling_concurrency=4)`。
同一客户端的所有采样器共用这 4 个名额，`sample()` 和 `sample_async()` 一起计数。
一次请求 8 个样本和分别调用 8 次 `num_samples=1` 都最多同时处理 4 个样本。
每个样本从提交到取得结果或失败占用一个名额，包括重试和轮询。空出名额后，排队的样本就可以开始。
其他客户端和流式采样独立运行。

设置上限后，同步单样本调用会等待有空位并取得服务端请求 ID 后再返回 future。
SDK 在后台继续轮询，调用方即使暂时不取结果，也不会阻塞后续样本。`.result(timeout=...)`
超时只结束本次等待，仍在执行的样本继续占用名额。

## 多样本与部分失败

`sample()` 和 `sample_async()` 在 `num_samples > 1` 时为每个样本独立提交请求。
SDK 按原始下标收集结果，每条请求独立使用传输层重试预算。指定 `seed` 时，
第 i 条使用 `seed + i`，下标从 0 开始。省略 `seed` 时不传随机种子。

全部成功时返回完整的 `SampleResponse`。部分成功时，SDK 等待所有子请求结束，
然后抛出 `PartialSamplingError`。由调用方决定能否使用不足一组的样本。
例如，当第 4 和第 7 条失败时，成功下标是 `[0, 1, 2, 4, 5, 7]`，失败下标是 `[3, 6]`。

```python
import mind_recursive as mr

try:
    response = sampler.sample(tokens, num_samples=8).result()
    indices = range(len(response.sequences))
except mr.PartialSamplingError as exc:
    response = exc.partial_response
    indices = exc.successful_indices
    for index, error in exc.failures.items():
        print(index, error)

for index, seq in zip(indices, response.sequences, strict=True):
    print(index, seq.tokens, seq.logprobs)
```

异步调用可在同一个 `try` 块中改用 `await sampler.sample_async(tokens, num_samples=8)`。
全部失败时抛出 `RequestFailedError`。等待超时后可对同一个 future 再次调用
`.result()`，已经提交的样本不会重新生成。流式采样单独处理，不抛出此部分成功异常。

## logprobs

采样出来的 token 的 logprob **无条件返回**，在 `seq.logprobs` 里。prompt 侧的
logprob 需要额外 prefill，所以都要显式开启。

### prompt 逐 token 打分

```python
resp = sampler.sample(tokens, prompt_logprobs=True).result()
resp.prompt_logprobs
```

只给最后 N 个 token 打分：

```python
resp = sampler.sample(
    tokens,
    prompt_logprobs=True,
    prompt_logprobs_last_n=16,
).result()
```

没打分的位置是 `None`。前面的前缀可以走服务端 prefix cache，所以给长 prompt 的短
后缀打分，开销接近后缀本身。

### top-k

```python
resp = sampler.sample(tokens, topk_sample_logprobs=5).result()
topk = resp.sequences[0].topk_logprobs

topk.row(0)        # [(token_id, logprob), ...]，best first
topk.to_rows()     # 每个位置一行
topk.k, topk.length
```

内部是行主序：位置 `i`、第 `j` 名在 `i * k + j`。空格子的 token id 是 0，logprob
是 `-99999.0`。

### 指定 token 打分

`target_prompt_logprobs` 接收一个 int64 张量，形状 `[len(prompt) - 1, K]`：

- 第 `i` 行对应 prompt 位置 `i + 1`；
- `-1` 表示该格不打分；
- 返回同形状张量，请求里是 `-1` 的格子返回 `0.0`。

```python
import numpy as np

ids = np.full((len(prompt_tokens) - 1, 1), -1, dtype=np.int64)
ids[position - 1, 0] = candidate_token_id

resp = sampler.sample(
    prompt_tokens,
    sampling_params=mr.SamplingParams(max_tokens=1),
    target_prompt_logprobs=mr.TensorData(ids, "int64"),
).result()
resp.target_prompt_logprobs
```

配 `max_tokens=1` 就是一次纯 prefill 打分。稀疏 CSR 也支持：给
`TensorData` 传 `sparse_crow_indices` / `sparse_col_indices`，只发送和返回点名的格子。

## 解码参数

```python
sampling_params=mr.SamplingParams(
    max_tokens=512,
    temperature=1.0,
    top_p=1.0,
    top_k=None,
    seed=None,
    stop=None,
    stop_tokens=None,
)
```

不传 `sampling_params` 时使用上面这组默认值。

`stop` 是文本停止序列，`stop_tokens` 是 token id 停止序列，两者在 wire 上合并成同一个
`stop` 字段。同时给两个会在本地报 `ValueError`。

## prompt_cache_hit_tokens

多样本结果中的 prompt 打分、候选 token 和 `prompt_cache_hit_tokens` 取自原始下标
最小的成功样本。各个请求的缓存命中情况可能不同，不能据此推算整组用量。

## 相关文档

- [训练](trainer.md)
- [Checkpoint 与续训](checkpoints.md)
- [Future 与错误](futures-and-errors.md)
