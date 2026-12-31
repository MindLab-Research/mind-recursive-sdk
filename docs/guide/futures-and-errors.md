# Future 与错误

训练和采样调用是异步的。它们返回 `APIFuture`，调用 `.result()` 才等待结果。

```python
out = trainer.forward_backward(batch).result()
```

## APIFuture

```python
future = trainer.forward_backward(batch)

future.request_id   # 服务端请求 id
future.done()       # 是否已经解析
future.result()     # 阻塞直到完成，返回结果
future.result(timeout=30)
```

- `.result()` 的结果会缓存，第二次调用不重新轮询。
- `.result(timeout=...)` 超时抛 `FutureTimeoutError`，但**服务端的请求仍在继续**。
  之后用更长的 timeout 再调用 `.result()` 仍然可以拿到结果。
- 训练循环中应调用 `.result()` 确认梯度计算完成。多样本采样和设置了[采样并发上限](sampler.md#采样并发)的单样本采样会在后台轮询。

`forward_backward` 的 batch 超过 chunk 预算时，SDK 会在内部提交多个请求，返回一个
组合 future。它同样有 `request_id`、`done()` 和 `result()`；`.result()` 在所有分块完成
后合并结果。

多样本采样的 `future.request_id` 是 SDK 本地的组标识。若部分请求失败，
可通过 `exc.failures` 查看各条原始异常及可用的请求号。先捕获
`PartialSamplingError` 再捕获其父类 `RequestFailedError`，详见[取回成功样本](sampler.md#多样本与部分失败)。

## 异常层级

所有异常都继承 `MindRecursiveError`：

```text
MindRecursiveError
├── ConfigurationError        本地配置或参数错误，未发请求
├── APIError                  HTTP 请求失败
│   ├── APIConnectionError    DNS / TCP / TLS / 连接重置
│   │   └── APITimeoutError   请求超时
│   ├── AuthenticationError   401
│   ├── PermissionDeniedError 403
│   ├── NotFoundError         404
│   ├── BadRequestError       400
│   ├── ConflictError         409
│   ├── GoneError             410
│   ├── PayloadTooLargeError  413
│   ├── RateLimitError        429
│   └── ServerError           5xx
├── RequestFailedError        任务执行失败
│   └── PartialSamplingError  多样本采样部分失败
├── FutureTimeoutError        result(timeout=) 超时
└── SessionClosedError        client 已关闭
```

`APIError` 上有 `status`、`category`、`path`、`body` 属性。服务端错误信封里的
`category` 是 `"user"` 或 `"server"`，可以区分“我传错了”和“后端出问题”。

## 重试

以下错误由传输层自动重试，次数由 `max_retries` 控制：

- 连接错误、超时；
- 429（读取 `Retry-After`）；
- 5xx。

4xx 不重试。重试预算耗尽后异常才抛给调用方。

future 的 `request_failed` 不自动重试。它表示 HTTP 调用成功但工作失败，例如所选模型后端不支持某种损失函数：

```python
from mind_recursive import RequestFailedError

try:
    trainer.forward_backward(batch, loss_fn="ppo").result()
except RequestFailedError as exc:
    print(exc.category, exc.error)
    # server UNSUPPORTED: loss_fn 'ppo' is not supported by this backend
```

`RequestFailedError` 携带服务端原文、`category`、`request_id` 和可选业务码 `code`。这里的 `request_id` 是用于轮询的异步任务号。

## 训练请求的顺序

同一 trainer 的同步和异步调用共用训练序号。提交时明确被拒的请求（例如同名保存冲突）
会把序号留给下一个调用。SDK 仍会抛出原始错误，不会自动覆盖已有产物。

拿到 future 后，即使任务执行失败，序号也已经使用。等待超时可以再次调用该 future 的
`.result()`。如果提交时发生网络超时、服务端 5xx 或响应丢失，服务端可能已经受理，
SDK 不会把这个序号分给其他操作。请先核对任务或产物状态，再决定是否继续。

如果并行提交的后续分块可能已入队，而前面的分块没有提交成功，继续训练可能应用不完整的梯度。
此时 SDK 会阻止该 trainer 继续提交有序请求，请[从检查点创建新 trainer](checkpoints.md)。

## 训练请求排障

训练与采样接口抛出的 `MindRecursiveError` 保留原始错误文案，并在末尾附带诊断信息（`site`、UTC `timestamp`、`operation`，HTTP 请求失败包含 `status`，异步 future 失败或超时标注实际提交的 `operation` 与 `future_id` 及请求号，不再附加轮询接口自身的 HTTP `200`/`408` 状态码）；非 SDK 异常通过 `Exception.__notes__` 附加同一摘要。摘要最多展示一个请求号，按以下顺序选择：

1. `gateway_request_id`：定位最后一次到达网关的请求。每次传输重试都有独立的网关号；网络超时未收到响应时，SDK 不会沿用前一次响应的网关号。
2. `trace_id`：没有可用网关号（如超时或连接中断）时展示本地发送的 W3C `traceparent` 中的 `trace_id`，用于串联同一次调用的多次重试。

程序也可直接读取异常上的 `gateway_request_id`、`trace_id`、`future_id` 等属性；其中 `future_id` 标识轮询对应的异步任务号（既有的 `RequestFailedError.request_id` 与 `FutureTimeoutError.request_id` 保持向后兼容）。

## 常见错误

| 现象 | 原因 |
|---|---|
| `ConfigurationError`，提示 base URL | `MIND_RECURSIVE_BASE_URL` 为空，或带了 `/train` 等上游前缀 |
| `AuthenticationError` | key 缺失、错误，或没有权限 |
| `NotFoundError` | 路径或资源不存在；先确认 base URL 没有带上游前缀 |
| `PayloadTooLargeError` | 单个 datum 超过 `fwdbwd` 预算；拆小数据或检查多模态 token 估算 |
| `FutureTimeoutError` | 训练或采样排队过久；请求仍在服务端继续，可稍后用更长 timeout 重试 |
| `SessionClosedError` | 调用了 `sc.close()` 之后又用 trainer / sampler / reporter |

## 日志

SDK 使用这些 logger：

| logger | 内容 |
|---|---|
| `mr.transport` | 请求失败与重试 |
| `mind_recursive.reporter` | 上报失败（只 warning） |
| `mr.trainer` | 分块与 Adam 参数 warning |
| `mr.service` | session 创建与关闭 |

```python
import logging
logging.getLogger("mind_recursive").setLevel(logging.INFO)
```

## 相关文档

- [训练](trainer.md)
- [采样](sampler.md)
- [API 参考](../reference/api.md)
