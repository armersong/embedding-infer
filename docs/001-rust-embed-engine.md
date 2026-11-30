# 轻量嵌入与重排微服务

## 背景与目标

rust实现的小的嵌入模型推理引擎,目前RAG都需要embedding model。例如bge。如果使用ollama/llamacpp等，都有点太重，先搜索网上是否有成熟的小的方案，如果没有，则实现一个

refine 1 (add):
是否可以支持独立微服务实现，外部通过类似openai的接口进行方案，相当于另外一个ollama/llama.cpp目标是针对embedding细分，并且是小巧快速

refine 2 (add):
确认，但web库，使用poem而不是axum

refine 3 (add):
模型加载的目录额外扫描可执行文件所在目录的models子目录下的文件

## 设计方案

产品定位是面向 RAG 的独立微服务：单二进制、百兆级常驻内存、毫秒级 CPU 推理，对外兼容 OpenAI 嵌入接口，并带重排。ollama 与 llama.cpp 面向通用生成，text-embeddings-inference 单实例绑定单模型且栈重。fastembed-rs 已覆盖 BGE 中英文、BGE-M3、量化模型与 BGE-Reranker，但是同步进程内库。选定方案把 fastembed-rs 与 poem 组成轻量服务。

- 方案 A：基于 fastembed-rs（ort 静态链接与 tokenizers）配合 poem 实现独立嵌入与重排微服务，含模型池、独立线程动态微批与 OpenAI 兼容协议。这是开发者确认的直接方案。
- 方案 B：基于 candle 手写编码器前向，配合 poem，不引入 ONNX Runtime。
- 方案 C：裁剪 text-embeddings-inference 或 llama.cpp 的外层路由，包装类 Ollama 管理命令。
- 对比：CPU 性能与模型覆盖度。方案 A 使用 ONNX Runtime 的 MLAS、AVX2、AVX-512、NEON 与 INT8，吞吐高于方案 B 的纯手写 FP32，并带现成重排模型。
- 对比：体积。方案 A 剥离权重后单文件约 20 至 25MB，常驻约 140 至 250MB。方案 C 的镜像与依赖达数百 MB 至 GB 级。
- 对比：弹性。方案 A 支持多模型懒加载、preload、max_loaded_models 淘汰与 keep_alive 卸载。方案 C 中 TEI 是单进程单模型。
- 对比：复杂度与回退。方案 A 用 EmbedBackend 与 RerankBackend 隔离推理与 poem 路由，可用内存桩配合 poem TestClient 离线验证。缺 ONNX Runtime 预编译库时，可在 backend 模块加纯 Rust 实现，HTTP 契约不变。
- 选定：A

选定方案的结构：

1. 协议与路由在 src/api.rs 与 src/server.rs，HTTP 框架只用 poem。
2. 推理在 src/backend.rs 与 src/worker.rs。每个已加载模型由独立 std::thread 独占会话。有界队列做背压。默认 1ms 微批窗口，凑满 max_batch_size 或窗口到期后一次批量推理，再按偏移经 oneshot 回填。worker 数乘 intra_threads 不超过物理核数。
3. 模型池与缓存在 src/registry.rs 与 src/cache.rs。别名映射、preload、按需加载、容量淘汰、keep_alive 卸载。查找顺序是显式 models-dir，然后可执行文件旁的 models，最后才是 HF_HOME 与 HF_ENDPOINT 在线缓存。
4. 命令行在 src/cli.rs 与 src/main.rs，子命令为 serve、pull、list、ps、embed。
5. 代价是链接 ort 预编译库。实现钉在 fastembed 4.9.1：更新版本自带的 ONNX Runtime 在 glibc 2.35 上无法链接。该版本没有 bge-m3，内置中文大模型用 bge-large-zh。ONNX 会话线程数由 fastembed 按机器并行度设置，intra_threads 只限制本进程同时常驻的模型槽位。回退是 Backend 抽象，不把 fastembed 类型漏到 HTTP 层。

## 接口与数据定义

HTTP 路由：

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | health | 预热完成后的健康检查 |
| GET | v1/models | OpenAI 模型列表，含扫描到的本地模型 |
| POST | v1/embeddings | OpenAI 嵌入。input 为字符串或字符串数组。encoding_format 为 float 或小端 float32 的 base64。dimensions 截断后重新 L2 归一化。可选 input_type 为 query 或 passage，query 时为 BGE 拼接中英文检索前缀 |
| POST | v1/rerank | 重排。字段为 model、query、documents、top_n、return_documents |
| POST | api/embed | Ollama 嵌入兼容 |
| GET | api/tags | Ollama 模型列表兼容 |
| GET | api/ps | 当前驻留模型 |

错误：非法参数 400，单次输入超限 413，队列满 429。

模型目录：

- 显式 models-dir 优先。
- 其次扫描可执行文件所在目录下的 models。current_exe 失败或该目录不存在时只记日志，启动不失败。
- 只登记一层子目录。子目录内有 model.onnx 或 onnx/model.onnx，并且带分词器文件，模型名取子目录名，用 try_new_from_user_defined 离线加载。
- 同名时不让在线缓存覆盖上述本地目录。
- list、GET v1/models、GET api/tags 都列出这些模型。

CLI：serve 接受端口、preload、keep_alive、max_loaded_models 与 models-dir。pull 写入本地缓存。list 列目录。ps 列驻留实例。embed 做单次向量化。

## 实施路径

- 初始化 Cargo.toml、.gitignore、src/error.rs 与 src/config.rs，引入 poem（含 test 特性）、fastembed、tokio、clap，实现服务配置、模型别名、BGE 中英文查询前缀。
- 实现 src/api.rs 与 src/cache.rs，完成 OpenAI、Rerank、Ollama 载荷，以及 float、base64、dimensions 截断重归一化与并发 LRU。
- 实现 src/backend.rs、src/worker.rs 与 src/registry.rs，封装在线与本地模型加载、可执行文件旁 models 扫描、动态微批、背压，以及 preload、max_loaded_models、keep_alive。
- 基于 poem 实现 src/server.rs、src/cli.rs、src/lib.rs 与 src/main.rs，打通上述路由与五个子命令。
- 编写 tests/service_test.rs 与 README.md，用 poem TestClient 与确定性推理后端验证微批、前缀、base64、空闲卸载、背压、models 扫描和 HTTP 契约。

## 测试与验收

1. HTTP 层只用 poem，不引入 axum。提供 GET health、GET v1/models、POST v1/embeddings、POST v1/rerank、POST api/embed、GET api/tags、GET api/ps。
2. POST v1/embeddings 支持单字符串与字符串数组、float 与 base64、dimensions 截断后重新 L2 归一化，以及按 query 或 passage 注入 BGE 中英文检索前缀。
3. 独立工作线程加有界队列做动态微批。并发请求按序切分返回。队列满返回 429，单次输入超限返回 413。
4. 模型池支持预热、按需加载、最大常驻数淘汰和 keep_alive 卸载，并支持 HF_HOME、HF_ENDPOINT、显式本地目录，以及可执行文件所在目录下 models 的额外扫描。目录缺失时启动不失败。同名时不覆盖显式 models-dir。
5. CLI 提供 serve、pull、list、ps、embed。
6. 离线通过 cargo test --all-targets，并且 cargo clippy --all-targets -- -D warnings 无警告。

## 注意事项

不包含生成式大语言模型文本流式生成、图像音视频多模态嵌入、持久化向量数据库、多节点调度，以及多租户鉴权计费。

推理线程不得阻塞 poem 的异步网络线程。已加载模型的会话只由所属工作线程做可变借用。卸载前须停止接收新请求并排空队列，再结束该线程。

`ps` 连接已经启动的 serve，读取 api/ps。它不维护第二份进程内模型表。

可执行文件旁的 models 只识别带分词器的 ONNX 子目录，不把单个孤立权重文件当作可加载模型。

## 相关文档

- [实施计划](../plans/rust-embed-engine/PLAN.md)
- [GGUF 推理后端](002-gguf-backend.md)
