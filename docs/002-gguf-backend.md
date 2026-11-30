# GGUF 推理后端

## 背景与目标

当前服务只加载 ONNX。本地模型必须是一层子目录，里面有 `tokenizer.json`，以及 `model.onnx` 或 `onnx/model.onnx`。`bge-m3` 走这条路径，用自包含的量化 ONNX。fastembed 4.9.1 的在线目录没有 `bge-m3`。

GGUF 是另一路常见分发：量化嵌入（`bge-m3`、`Qwen3-Embedding`、Nomic）和 Cross-Encoder 重排（`bge-reranker-v2-m3`）经常只有 GGUF。本方案在不替换 ONNX、不改 HTTP 契约的前提下，增加可选的 GGUF 后端。

约束来自现有实现：

- HTTP 仍只用 poem。路由、OpenAI / Ollama 载荷、LRU、微批队列、`serve` / `pull` / `list` / `ps` / `embed` 保持不变。
- 推理继续放在 `ModelEngine` 后面。每个已加载模型仍由一条 `std::thread` 独占会话，不阻塞 poem 的异步线程。
- 运行环境是 glibc 2.35。fastembed 钉在 4.9.1，因为更新版本自带的 ONNX Runtime 在这个 glibc 上链不上。
- `./build.sh musl` 用 `musl-gcc` 做静态链接。当前 release 二进制约 39MB。
- `pull` 只下载内置目录里的模型。GGUF 与本地 `bge-m3` 一样，由使用者放进 `models/`，不进版本库。

## 设计方案

- 方案 A：用 Cargo feature `gguf` 链入 `llama-cpp-2`（`llama.cpp` 的 Rust 绑定）。GNU 构建默认打开。模型发现仍在 `src/config.rs`，推理新增 `src/backend_gguf.rs`，经现有 `ModelEngine` 交给 `Worker`。
- 方案 B：用 candle 纯 Rust 读 GGUF 并手写前向。不引入 C++。
- 方案 C：把 `llama-server` 当作子进程，本服务用 loopback HTTP 转发。
- 对比：模型覆盖。方案 A 覆盖 BERT、XLM-RoBERTa（`bge-m3`）、Nomic，以及 Qwen / Gemma 一类 decoder 嵌入，也覆盖 `llama.cpp` 的 `RANK` 池化重排。方案 B 的 GGUF 路径偏 decoder 大模型，BERT、XLM-R、Nomic 和 Cross-Encoder 要逐个补结构和分词器解析。方案 C 的覆盖与 A 相同。
- 对比：CPU 量化性能。方案 A 用 ggml 的 AVX2、AVX-512、NEON，以及 Q4_K_M、Q8_0。方案 B 的纯 Rust 量化算子慢于 ggml。方案 C 的算力与 A 相同，每次请求多一跳本机 HTTP。
- 对比：交付形态。方案 A、B 仍是单二进制。方案 A 的体积增量估算 8 至 15MB，未实测。方案 B 增量更小，估算 3 至 8MB，未实测。方案 C 要另发一份 `llama-server`，并管理端口、崩溃拉起和进程退出，偏离单二进制。
- 对比：构建。方案 A 需要 CMake 和 C++17。`musl-gcc` 只覆盖 C，没有静态 `libstdc++`，直接打开 `gguf` 会让 `./build.sh musl` 失败。方案 B 保持纯 Rust，`musl` 不用改。方案 C 不把 C++ 链进本仓库，但部署变重。
- 选定：A。`gguf` 做成 feature，默认只在 gnu 构建打开。`musl` 用 `--no-default-features` 保持现有纯 ONNX 静态二进制。HTTP、缓存和微批框架不重写。

选定方案的结构：

1. 发现与元数据在 `src/config.rs`。本地模型从「只有 ONNX」改成 ONNX 或 GGUF。任务类型和向量维度从 GGUF 头读取，不再只靠内置目录的名字表。
2. 推理在新文件 `src/backend_gguf.rs`，由 `src/backend.rs` 按模型格式分发。ONNX 仍走 `fastembed_factory`。未打开 `gguf` feature 时，遇到 `.gguf` 返回明确错误，而不是落到 fastembed。
3. 会话所有权在 `src/worker.rs`。`llama.cpp` 的 context 借用 model，不能把这对借用塞进一个可以跨线程移动的 `Box<dyn ModelEngine>`。加载改到工作线程内部完成。
4. 模型池仍在 `src/registry.rs`。加载、淘汰、`keep_alive` 卸载的规则不变。顺带把常驻条目的 `size` 填成权重文件字节数。今天这里写死为 0。
5. 命令行只增加推理参数，不增加下载来源。`pull` 继续只拉内置 ONNX 目录。

## 接口与数据定义

HTTP 不新增字段，也不改状态码。`input_type`、`dimensions`、base64、重排的 `top_n` 仍由现有 `src/api.rs` 处理。GGUF 引擎返回的向量在出口做与 ONNX 相同的 L2 归一化，避免 `/v1/embeddings`、`/api/embed` 和 `embed` 子命令的归一化不一致。

本地模型格式：

```text
Onnx { onnx }
Gguf { path, task, dim }
```

`task` 为嵌入或重排。`dim` 来自 GGUF 元数据，没有则空。

扫描规则，仍只看 `models/` 下一层：

| 路径 | 模型名 | 条件 |
|---|---|---|
| `models/<name>/model.onnx` 或 `models/<name>/onnx/model.onnx`，且有 `tokenizer.json` | 目录名 | 现有规则，不变 |
| `models/<name>.gguf` | 文件名去掉后缀 | 单文件 |
| `models/<name>/*.gguf` | 目录名 | 目录内恰好一个 `.gguf` |

同一层里 ONNX 子目录和同名 `.gguf` 同时存在时，ONNX 优先，避免已经部署的 `bge-m3` 被新文件悄悄换后端。分片文件（`*-00001-of-00002.gguf`）首版拒绝，并在错误里写明只接受单文件。孤立的 `flat.onnx` 继续忽略。

GGUF 头只顺序读开头几 KB 的 KV，不映射权重。用于分类的键：

- `general.architecture`，再读 `{arch}.pooling_type`。值为 `RANK` 时任务是重排，其余是嵌入。
- `{arch}.embedding_length` 写入 `dim`。
- `{arch}.context_length` 作为默认上下文上限。

这样本地重排模型不再依赖内置名字表。今天 `ModelSource::task()` 对不在目录里的本地模型一律当成嵌入，GGUF 重排会被拒掉或走错引擎。

Query 前缀保持现状：只有内置 BGE 目录在 `input_type=query` 时加中文或英文检索前缀。GGUF 文件名不猜测前缀。Nomic、E5 等需要前缀的模型，由调用方写入文本。这与 README 对本地 ONNX 的约定一致。

`llama-cpp-2` 的具体类型名在实现时按选定 crate 版本核对。设计上的不变量是：

- 进程内只初始化一次 llama 后端。它的日志回调接到本服务的日志，不能继续往 stderr 刷 ggml 的默认输出。未实现日志模块时，回调丢弃。
- `LlamaModel` 与 `LlamaContext` 在工作线程里创建，context 不逃出该线程。`Worker::spawn` 改为接收加载闭包，或接收 factory 与 `ModelSource`，在线程入口调用。不要把自借用结构放进 `Box<dyn ModelEngine>`。
- 嵌入上下文打开 embedding 模式。`n_threads` 与 `n_threads_batch` 使用配置里的 `intra_threads`。fastembed 4.9.1 忽略这个参数，GGUF 路径让它真正限制会话线程。
- 池化默认跟随 GGUF 元数据：`CLS`、`MEAN` 或 `LAST`。不在代码里按模型名写死。
- 微批窗口仍然按条数在 `Worker` 里合并。GGUF 引擎内部再按 token 切开：先分词，单条超过上下文的截断并记一条警告，再按「token 总数不超过 `n_batch`」且「序列数不超过 `n_seq_max`」拆成多次 decode 或 encode。BERT、XLM-R、Nomic 走双向 encode。Qwen、Mistral 一类走因果 decode，池化取最后一枚非填充 token。每批开始前清空 KV cache。双向编码若要求 `n_ubatch` 不小于单条 token 数，按该条的 token 数抬高这一批的 `n_ubatch`，而不是静默截断。
- 重排只支持 `RANK` 池化的 Cross-Encoder。一条样本是 query、分隔 token、document，分隔符用该模型自己的 SEP 或 EOS。分数读 rank logit。不支持生成式重排（例如 Qwen3-Reranker 那种靠 chat template 和 yes/no logit 的模型）。

加载失败要能区分三类，并映射到现有错误：文件不可读或头损坏是推理错误；架构不是嵌入也不是 `RANK` 是非法请求；二进制没开 `gguf` feature 是非法请求，正文写明 `built without gguf feature`。

CLI 在实现时可以加两个可选项，默认不改变现有命令行：

- `--n-ctx`：上下文长度。缺省取模型元数据上限与 8192 的较小值。
- `--n-gpu-layers`：首版固定为 0，不暴露，除非单独立项做 GPU。

`Resident.size` 改为权重文件长度。ONNX 用 `model.onnx` 的字节数，GGUF 用 `.gguf` 的字节数。`/api/ps` 因此不再总是 0。这是字段补全，不是新接口。

## 实施路径

按一名熟悉这段代码的工程师估算，不含下载模型的等待。

| 阶段 | 内容 | 估算 |
|---|---|---|
| M1 发现 | `gguf` feature、`ModelFormat`、扫描、GGUF 头解析、扫描单测 | 0.5 天 |
| M2 嵌入 | `llama-cpp-2`、工作线程内加载、token 切批与截断、encode/decode、L2、`intra_threads` | 1.5 至 2 天 |
| M3 重排 | `RANK` 识别、query/document 拼 token、打分 | 0.5 至 1 天 |
| M4 验收 | 与 ONNX 或参考实现的余弦对齐、超长与并发、`build.sh` 的 gnu/musl、README | 1 天 |
| 可选 | `prepare_source` 不再在全局锁里加载大模型 | 加 0.5 天 |
| 可选 | CUDA 或 Vulkan，以及 `--n-gpu-layers` | 加 0.5 至 1 天 |
| 可选 | `pull` 从 Hugging Face 拉单个 GGUF | 加 1 天 |

首版只做 M1、M2、M4 里的嵌入验收：约 2.5 至 3 天。加上 Cross-Encoder 重排约 3.5 至 4.5 天。三个可选项都做约 5.5 至 7 天。

建议顺序：

1. 先做 CPU 嵌入。gnu 默认打开 `gguf`，musl 关闭。用同一句文本比较本地 `bge-m3` ONNX 与一个 `bge-m3` GGUF，余弦不低于 0.99。再加一个 decoder 嵌入（如 Qwen3-Embedding）确认 `LAST` 池化。
2. 精度和内存可接受后，再做 `RANK` 重排。
3. 最后才考虑解锁加载、GPU 和 `pull`。一个 0.6B 到 4B 的 GGUF 从 mmap 到 context 就绪要数百毫秒到数秒。今天 `prepare_source` 持有已加载模型的互斥锁做加载，这段时间其他模型的请求会被堵住。首版可以接受，但要在 README 写明。

`build.sh` 的 musl 分支在检测不到 `x86_64-linux-musl-g++` 时自动去掉 default features，并在 stderr 写明这次二进制没有 GGUF。不要让 musl 构建因为 C++ 工具链缺失而失败。本机已有 cmake、clang++、g++、musl-gcc，没有 musl 的 C++ 编译器。

## 测试与验收

1. 扫描单测覆盖：ONNX 子目录仍在，`models/<name>.gguf` 与「目录内恰好一个 gguf」能列出，同名时 ONNX 胜出，分片 GGUF 与 `flat.onnx` 不列入。现有 `config_scan_and_priority` 继续通过。
2. 头解析单测用截出的 GGUF 头字节，不依赖完整权重：嵌入得到 `Embed` 和维度，`RANK` 得到重排。
3. `gguf` feature 关闭时，解析到 `.gguf` 的加载返回 `built without gguf feature`。`cargo test` 在默认 feature 下仍用 `deterministic_factory`，不下载、不链入真实推理即可离线通过。
4. 打开 `gguf` 的 gnu release 能编过。`./build.sh musl` 在没有 musl C++ 时仍编过，且二进制不包含 GGUF。
5. 真机对齐至少两个嵌入 GGUF：一个与现有 `bge-m3` ONNX 比余弦，不低于 0.99；一个 decoder 模型能返回非空、已归一化的向量。重排阶段另用一个 `RANK` 模型，相关文档的分数高于不相关文档。
6. 超长输入被截断且服务不崩溃。队列满仍是 429，条数或字节超限仍是 413。空闲卸载能释放 GGUF 会话。
7. HTTP 路径与 JSON 字段无变化。`cargo test --all-targets` 与 `cargo clippy --all-targets -- -D warnings` 在选定 feature 组合下通过。

## 注意事项

不在首版范围内：生成式重排、GPU offload、多文件 GGUF 分片、`pull` 下载 GGUF、把 ONNX 转换成 GGUF、稀疏或 ColBERT 向量。

主要风险：

- musl 与 C++ 静态链接冲突。不隔离 feature 就会弄坏现有 `./build.sh musl`。
- 不同转换脚本导出的 GGUF 在 BOS、EOS、SEP 和池化上不一致。漏一个特殊 token 时向量仍能返回，但余弦会掉下去。所以验收必须有数值对齐，不能只看 HTTP 200。
- `llama-cpp-sys-2` 首次编译 C++ 大约 1 到 3 分钟。实现时钉死 crate 版本，避免绑定 API 跟着上游漂。
- 全局锁内加载大 GGUF 会卡住同进程里其他已加载模型。首版记录这个行为，不把它伪装成已隔离。

未决项，实现前需要定：

- 首版模型清单是否包含 decoder 嵌入，以及是否包含 `RANK` 重排。
- `musl` 产物是否必须带 GGUF。默认方案是不带。
- 是否在首版做 GPU。默认不做。

## 相关文档

- [轻量嵌入与重排微服务](001-rust-embed-engine.md)
- [实施计划](../plans/rust-embed-engine/PLAN.md)
