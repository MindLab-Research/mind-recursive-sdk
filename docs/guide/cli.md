# 命令行 `mind-recursive`

CLI 是 `UserClient` 的薄封装，随 SDK 一起发布。

```bash
uv tool install mind-recursive      # 安装到独立环境并把 mind-recursive 放进 PATH
uvx mind-recursive auth whoami      # 或免安装直接运行（包名和命令名都是 mind-recursive）
mind-recursive auth login --server https://<relay-origin>
mind-recursive --help
```

## 命令范围

| 组 | 命令 |
|---|---|
| `auth` | `login` `logout` `whoami` |
| `capabilities` | `list` |
| `dataset` | `upload` `list` `show` `rows` `report` `note` `delete` `download` |
| `train` | `start` `retry` `list` `show` `cancel` `rename` `delete` `wait` `progress` `metrics` `metric-keys` `result` `events` `package list` `package show` |
| `model` | `list` `show` `lineage` `delete` |
| `deployment` | `create` `list` `show` `stop` `start` `delete` `infer` |

托管训练目前只有 SFT。RL / GRPO 用 `ServiceClient` 在 Python 里编排，没有命令行形式；训练循环、采样、异步方法同理。

## 凭证与服务地址

优先级：命令行参数 > 环境变量 > 配置文件。`--server`、`--api-key`、`--json` 放在子命令前后都可以。

| 项 | 环境变量 |
|---|---|
| 服务地址 | `MIND_RECURSIVE_BASE_URL`（与 SDK 相同） |
| API key | `MIND_RECURSIVE_API_KEY`（与 SDK 相同） |
| 配置文件 | `MIND_RECURSIVE_CONFIG`，默认 `~/.mind-recursive/config.toml` |

`auth login` 先用 `GET /me` 校验再保存，文件权限 0600、目录 0700。`--server` 填 relay origin。

## 退出码与 `--json`

| 码 | 含义 |
|---|---|
| 0 | 成功 |
| 1 | 请求失败 |
| 2 | 用法错误（命令写错、参数不合法、超参不符合算法包 schema） |
| 3 | 未登录或认证失败 |
| 10 / 11 / 12 | `train wait`：失败 / 已取消 / 等待超时（`--max-wait`） |

`--json` 输出 SDK 解析后的字段。需要服务端原始 payload 的对象（`Execution`、`ModelVersion` 等）带 `raw` 字段。
