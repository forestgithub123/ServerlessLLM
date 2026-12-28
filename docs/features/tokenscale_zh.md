---
sidebar_position: 6
---

# TokenScale 自动扩缩容（入门说明）

这份说明写给刚接触大模型推理、也不太熟悉代码的读者。它解释这次在
ServerlessLLM 的 Prefill/Decode（PD）分离上新加了什么、怎样打开，以及
怎样从日志和返回结果确认功能真的在工作。

## 先用几句话理解背景

一次聊天请求可以分成两段：

1. **Prefill（预填充）**：模型先读完整段输入。这一段决定你要等多久才看到
   第一个字，这个等待时间叫 TTFT。
2. **Decode（解码）**：之后一个字一个字往外写。这一段决定后面每个字出来
   有多快。

PD 分离就是把这两段放到不同的 GPU 实例上。请求少的时候，1 个 prefill
加 1 个 decode（常叫 1P1D）就够了。请求突然变多时，系统需要再加机器。

**TokenScale** 做两件事：

- **Token Velocity 扩缩容**：不看“现在有几个请求”，而看“每秒进来多少
  token”。长请求和短请求的工作量差很多，按 token 算更接近真实压力。
- **Convertible Decoder（可转换解码器）**：有一类实例平时闲着或作为备用，
  启动方式是完整引擎。当 prefill 忙不过来时，网关把**原始请求**直接交给
  它，让它自己做完 prefill 和 decode，不必再经过 prefill 实例。

默认部署**不会**打开这些行为。原来的按并发数扩缩容，以及 1P1D 路径，都
保持不变。

## 怎样打开

部署 PD 模型时，把自动扩缩容策略设为 `token_velocity`，并提供一份
capacity profile（容量表）：

```bash
sllm deploy --config examples/sglang_pd/sglang_pd_tokenscale_config.json
```

关键配置如下：

| 配置项 | 作用 |
| --- | --- |
| `auto_scaling_config.policy` | 设为 `token_velocity` 才打开 TokenScale。默认仍是 `concurrency`。 |
| `capacity_profile` | Token Velocity 表的路径。必须换成你自己测出来的数字。 |
| `convert_instance` | 要保留多少个 convertible 实例。 |
| `convert_max_request` | 每个 convertible 同时最多处理多少请求。 |
| `convertible_warmup_s` | 第一个请求到达后，要等多少秒才允许 convertible 接手。官方代码默认 60 秒。 |
| `stabilization_window_seconds` | 缩容前先看最近一段时间里算出的最大需求，避免刚降一点就缩容。 |
| `min_life_time` | 实例至少活这么久才允许被关掉。 |
| `scale_down_to_zero_grace_period` | 最近还有请求时，不会缩到 0。 |

示例配置里的
`examples/sglang_pd/capacity_profiles/placeholder_unmeasured.json`
是**占位表**，数字是编的，只为了让程序能启动。官方仓库里的
Llama-3.1-8B、Qwen-2.5-32B 表只适用于论文里的模型和硬件，不能直接套到
别的 GPU 上。真正上线前，要在目标模型和 GPU 上重新测量 prefill、decode
和 convertible 的速度。

## 怎样判断功能已经打开

### 看日志

控制器日志里应出现类似内容：

- `TokenScale enabled: profile=...`
- `TokenScale Token Velocity active`
- `TokenScale <model> pools running=... desired=... arrival_tps=...`
- 请求到来时：`TokenScale route request=... exceed=... decision=...`
- 真正走 convertible 时：`TokenScale convertible routing ... skip_prefill=true`

如果 `policy` 仍是 `concurrency`，日志只会打印原来的
`PD pools running=... desired=...`，不会出现 TokenScale 字样。

### 看一次请求的返回结果

每个生成结果里都有 `sllm_metrics`：

- 普通 PD 路径：`sllm_metrics.tokenscale.path` 为 `pd`，并且
  `role_path` 为 `pd`。
- Convertible 路径：`role_path` 为 `convertible`，
  `tokenscale.skip_prefill` 为 `true`。这时 prefill 实例不会收到这个请求。

### 看指标接口

```bash
curl "http://127.0.0.1:8343/v1/pd_metrics?model=<你的模型名>"
```

返回里重点看：

- `tokenscale.enabled`：是否打开 TokenScale
- `arrival_input_token_rate`：按**请求到达时间**统计的每秒输入 token 数
- `bucket_token_rates`：按输入/输出长度分桶后的 token 速率
- `pools.convertible`：当前 convertible 实例
- `tokenscale.profile_placeholder`：如果是 `true`，说明还在用占位表

## 这次没有做的论文功能

官方开源代码本身也没有完整实现论文里的全部设计。这一版同样先不做：

- 用训练好的模型预测输出长度（现在和官方代码一样，使用请求里的
  `max_tokens`）
- 运行中自动调整 convertible 数量
- 按 SLO 限制 convertible 上的 prefill 块大小

另外，本仓库里的 convertible 实例是单独的完整引擎池，不是 decode 池里
改个标记。原因是 SGLang 的 decode 实例不能在本地重新做 prefill。

真实 GPU 上的扩缩容是否及时、convertible 接手后输出是否正确，还需要在
有 GPU 的机器上验证。
