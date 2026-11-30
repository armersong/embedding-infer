# Plan: rust-embed-engine

## Original Request

rust实现的小的嵌入模型推理引擎,目前RAG都需要embedding model。例如bge。如果使用ollama/llamacpp等，都有点太重，先搜索网上是否有成熟的小的方案，如果没有，则实现一个

refine 1 (add):
是否可以支持独立微服务实现，外部通过类似openai的接口进行方案，相当于另外一个ollama/llama.cpp目标是针对embedding细分，并且是小巧快速

refine 2 (add):
确认，但web库，使用poem而不是axum

refine 3 (add):
模型加载的目录额外扫描可执行文件所在目录的models子目录下的文件

## Technical Description

产品定位与社区生态结论：

面向 RAG 细分赛道构建一个「专精 Embedding 与 Rerank 的轻量版 Ollama」独立微服务（单二进制分发、百兆级内存驻留、毫秒级 CPU 推理、开箱兼容 OpenAI 接口）。前期调研表明：ollama 与 llama.cpp 面向通用生成式大模型，运行时与调度层偏重；Hugging Face 的 text-embeddings-inference（TEI）工程栈庞大且单实例绑定单模型；而 Rust 社区成熟的 fastembed-rs（v7，约 1.1k stars）已提供高性能 ONNX Runtime 推理、30 余种主流嵌入模型（含 BGE 中英文系列、BGE-M3 及 INT8 量化版）与重排模型（BGE-Reranker），但仅是同步进程内库，缺少独立微服务协议层、并发微批调度与类 Ollama 的模型生命周期管理。将 fastembed-rs 与轻量高效的 Rust Web 框架 poem（3.x，泛型开销小、编译快、内置 TestClient）结合，可形成兼具成熟推理内核与极简服务体验的独立微服务。

多方案设计对比与选型：

- 方案 A：基于 fastembed-rs（ort 静态链接与 tokenizers）配合 poem Web 框架实现独立轻量嵌入与重排微服务（对应开发者确认的直接方案），内置类 Ollama 模型池管理、独立线程动态微批调度与 OpenAI 兼容协议。
- 方案 B：基于纯 Rust 张量框架 candle 手写编码器前向计算并配合 poem 构建独立微服务，不引入 ONNX Runtime。
- 方案 C：基于 Hugging Face text-embeddings-inference 或 llama.cpp 裁剪改造外层路由，包装类 Ollama 管理命令。
- 对比：CPU 推理性能与模型覆盖度——方案 A 直接利用 ONNX Runtime 的 MLAS、AVX2、AVX-512、NEON 及 INT8 量化加速，CPU 吞吐比方案 B 纯手写 FP32 快约 2 至 3 倍，且原生覆盖 30 余款嵌入模型与 Cross-Encoder 重排模型；方案 B 需逐一适配模型结构且缺少现成 CPU 动态 INT8 图优化。
- 对比：服务体积与编译体验——方案 A 采用 poem 替代重度泛型嵌套的 Web 栈，剥离模型权重后单文件二进制约 20 至 25MB，常驻内存约 140 至 250MB；方案 C 镜像与依赖体量达数百 MB 至 GB 级，违背小巧快速目标。
- 对比：微服务弹性与易用性——方案 A 支持类 Ollama 的多模型按需懒加载、启动预热（preload）、最大常驻模型上限淘汰与空闲超时自动卸载（keep-alive），单进程即可同时服务 BGE 嵌入与重排；方案 C 中 TEI 受限于单进程单模型架构。
- 对比：工程复杂度与可回退性——方案 A 通过内部 EmbedBackend 与 RerankBackend 特征隔离推理引擎与 poem 路由调度层，核心服务代码精简高内聚、可离线用内存桩配合 poem TestClient 做毫秒级确定性验证；后续若特定平台需纯 Rust 无 C++ 链接后端，可按 cargo feature 无缝扩展后端实现而不改动任何外部 HTTP 契约。
- 选定：A

选定方案核心架构、代价与回退办法：

1. 协议与路由层（src/api.rs 与 src/server.rs，基于 poem 3.x）：
   - OpenAI 标准接口：实现 POST v1/embeddings（支持单字符串与字符串数组输入、float 与小端浮点 base64 两种 encoding_format、Matryoshka dimensions 截断重归一化，以及可选扩展字段 input_type 自动为 BGE 查询拼接中英文检索指令前缀）与 GET v1/models。
   - RAG 二阶段重排接口：实现兼容 Cohere、Jina 与 Dify 规范的 POST v1/rerank（支持 model、query、documents、top_n、return_documents），单服务闭环召回与精排。
   - Ollama 兼容与运维接口：实现 POST api/embed、GET api/tags、GET api/ps 与 GET health，支持现有生态客户端仅修改 base_url 零代码切换，并提供统一请求体大小限制、错误码映射（超限 413、队列满载 429、非法参数 400）与耗时日志。
2. 零锁工作线程与动态微批调度器（src/backend.rs 与 src/worker.rs）：
   - 针对 fastembed 会话推理要求可变借用（&mut self）且属 CPU 密集阻塞操作的特点，每个已加载模型由独立 std::thread 独占会话实例，绝不阻塞 Tokio 异步网络线程，也无需互斥锁争用。
   - 前置有界 mpsc 请求队列实现背压保护；队列空闲收到首条请求时低延迟直通或按极短微批窗口（默认 1ms，可配）聚合后续并发请求，凑满 max_batch_size 或窗口到期后合并为单次底层批量推理，再按偏移切片通过 oneshot 通道回填各连接，兼顾单条 1 至 2ms 延迟与高并发吞吐。
   - 严格限制工作实例数乘单实例 intra_threads 不超过宿主机物理核数，防止 ONNX 线程池过度订阅引发抖动。
3. 类 Ollama 模型生命周期池与热点缓存（src/registry.rs 与 src/cache.rs）：
   - ModelRegistry 负责模型别名映射（如 bge-small-zh、bge-small-en、bge-large-zh、bge-reranker-base 等简写映射至标准模型枚举或本地模型目录）、启动预加载、按需首次加载、max_loaded_models 容量淘汰以及 keep_alive 空闲定时卸载释放内存。fastembed 4.9.1 的目录没有 bge-m3，所以内置中文大模型用 bge-large-zh。
   - 同时支持在线缓存模式（原生兼容 HF_HOME 与 HF_ENDPOINT 镜像目录）、显式离线目录，以及可执行文件旁的 models 目录。启动时用 current_exe 取可执行文件所在目录，再拼接 models；该目录不存在或 current_exe 失败时只记日志并跳过，不中断启动。扫描一层子目录：含 model.onnx 或 onnx/model.onnx 且带分词器文件的子目录登记为一个本地模型，模型名取该子目录名，经 try_new_from_user_defined 离线加载。同名冲突时显式 models-dir 优先于可执行文件旁 models，二者都优先于在线缓存，避免同名内置模型抢先走网络。
   - list 与 GET v1/models、GET api/tags 列出扫描到的本地模型。
   - 前置基于哈希键的并发安全 LRU 向量缓存，直接命中高频重复查询词。
4. 命令行与单二进制交付（src/cli.rs 与 src/main.rs）：
   - 提供 serve（启动 poem 微服务）、pull（预拉取模型到本地缓存）、list（列出支持模型与本地缓存状态）、ps（查询运行中实例驻留状态）及 embed（本地或远程快速测试向量化）子命令。
5. 代价与回退办法：
   - 代价：编译期与链接期需引入 ort 预编译静态库（二进制比纯手写张量方案大数 MB）。fastembed 7 自带的 ONNX Runtime 在 glibc 2.35 上无法链接，因此实现钉在 fastembed 4.9.1。该版本的 ONNX 会话线程数固定为机器并行度，intra_threads 只作为本进程模型槽位预算。ps 通过连接已启动的 serve 读取 api/ps。
   - 回退办法：Web 协议、微批队列、LRU 缓存与生命周期管理全部建立在抽象的 Backend 接口之上，与 fastembed 具体类型解耦；若特殊目标架构缺少预编译 ONNX Runtime，可在 backend 模块增补纯 Rust 备选实现，上层 poem 服务与客户端协议完全不变。

## Implementation Approach

commands: plan-s, plan-approve, build-s
format: gen4
out-of-scope: 生成式大语言模型文本流式生成、图像音视频多模态嵌入、持久化向量数据库存储引擎、多节点分布式调度与复杂多租户鉴权计费系统
paths:
- .gitignore
- Cargo.toml
- Cargo.lock
- README.md
- src/lib.rs
- src/error.rs
- src/config.rs
- src/api.rs
- src/cache.rs
- src/backend.rs
- src/worker.rs
- src/registry.rs
- src/server.rs
- src/cli.rs
- src/main.rs
- tests/service_test.rs

## Todolist

- T-1 | done | config 单测通过 | verify: cmd: cargo test --lib config
- T-2 | done | api 与 cache 单测通过 | verify: cmd: cargo test --lib
- T-3 | done | fastembed 加载、微批、模型池单测通过 | verify: cmd: cargo test --lib
- T-4 | done | poem 路由与五个子命令可编译 | verify: cmd: cargo check --all-targets
- T-5 | done | 离线契约测试与 clippy 通过 | verify: cmd: cargo test --all-targets && cargo clippy --all-targets -- -D warnings

## Acceptance Criteria

1. 微服务 HTTP 层完全使用 poem 框架实现（不引入 axum），对外正确提供 GET health、GET v1/models、POST v1/embeddings、POST v1/rerank 以及兼容 Ollama 的 POST api/embed、GET api/tags、GET api/ps 接口。
2. POST v1/embeddings 兼容 OpenAI 协议，支持单字符串与字符串数组输入、float 与 base64 两种向量编码格式、dimensions 维度截断后重新 L2 归一化，并支持按查询或文档类型自动注入 BGE 中英文检索前缀。
3. 推理调度采用独立工作线程加有界队列动态微批处理机制，并发请求可在微批窗口内合并执行并准确按序切分返回，队列满载或单次输入超限时返回对应 429 或 413 状态码。
4. 模型池支持启动预热加载、首次请求按需加载、最大常驻模型数淘汰以及基于 keep_alive 的空闲超时自动卸载回收，并同时支持 fastembed 内置模型缓存（兼容 HF_HOME 与 HF_ENDPOINT）、显式本地目录，以及可执行文件所在目录下 models 子目录的额外扫描。该目录缺失时启动不失败；识别到的模型出现在模型列表中，且同名时不覆盖显式 models-dir。
5. CLI 提供 serve、pull、list、ps、embed 子命令，满足类 Ollama 的独立服务启动、模型预拉取与运行态查看需求。
6. 基于 poem TestClient 的端到端集成测试与全部单元测试在离线环境下通过 cargo test --all-targets，且全工程通过 cargo clippy --all-targets -- -D warnings 零警告检查。

## Review
status: pass
approved-by: user
approval-command: plan-approve
R-1 | pass | slug rust-embed-engine 合法，七个二级标题齐全，结构检查退出 0
R-2 | pass | Original Request 保留开发者原文，refine 1 到 3 连续且均为 add，生效需求超过 10 个码点
R-3 | pass | commands 为 plan-s, plan-approve, build-s，format 为 gen4，out-of-scope 非空，paths 共 16 项
R-4 | pass | paths 均为仓库内相对路径，无绝对路径、无上级目录、无尾斜杠，且不含本 PLAN.md
R-5 | pass | Todolist 为 T-1 到 T-5 连续编号，状态均为 todo，verify 均为非空 cmd
R-6 | pass | 全文不涉及下载配置结构与 schema 同步规则
R-7 | pass | 全文不涉及板级引脚、总线驱动或设备树
R-8 | pass | 方案 A、B、C 中方案 A 为开发者确认的 fastembed-rs 加 poem 方案，四条对比覆盖性能、体积、弹性与复杂度，选定行在对比之后且为 A
R-9 | pass | 重新审查已清除内容重置标记，Build Log 无历史完成记录，全文无凭据字面量
R-10 | pass | Implementation Approach 与 Todolist 未出现未在生效需求中点名的设备操作
## Build Log

- T-1 | done | exit 0 | cargo test --lib config 通过：BGE 前缀、别名、models 扫描与显式目录优先
- T-2 | done | exit 0 | cargo test --lib 通过：base64、dimensions、超限 413、rerank 排序与 LRU
- T-3 | done | exit 0 | cargo test --lib 通过：models 扫描、微批、队列满、前缀与空闲卸载
- T-4 | done | exit 0 | cargo check --all-targets 通过：poem 路由与 serve、pull、list、ps、embed
- T-5 | done | exit 0 | cargo test --all-targets 通过 15 项，clippy -D warnings 无警告

