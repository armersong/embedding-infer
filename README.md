# rust-embed-engine

面向 RAG 的小型嵌入与重排服务。HTTP 使用 poem，推理使用 fastembed 4.9.1。fastembed 7 依赖的 ONNX Runtime 1.31 需要更新的 glibc，当前钉在 4.9.1，以便在 glibc 2.35 上静态链接。

```bash
./build.sh
./build.sh musl
```

`./build.sh` 默认编 gnu，产物是 `target/release/rust-embed-engine`。`./build.sh musl` 编对应的 `linux-musl` 目标，产物在 `target/<triple>/release/rust-embed-engine`。第一个参数不是平台名时，会原样传给 `cargo`。

## 内置模型

`pull` 只能下载目录里的模型：`bge-small-zh`、`bge-small-en`、`bge-large-zh`、`bge-reranker-base`。fastembed 4.9.1 没有 `bge-m3`，`pull bge-m3` 会失败。

下载走 Hugging Face。设置了 `HF_HOME` 时缓存放在那里，否则放在启动时工作目录下的 `.fastembed_cache`。镜像用 `HF_ENDPOINT`。

```bash
bin=./target/release/rust-embed-engine
"$bin" pull bge-large-zh
"$bin" list
"$bin" embed --model bge-small-en --text "hello" --input-type query
```

## 本地模型（含 bge-m3）

把 ONNX 模型放进一层子目录。目录名就是请求里的 `model`。必须有 `tokenizer.json`，以及 `model.onnx` 或 `onnx/model.onnx`。`config.json`、`tokenizer_config.json`、`special_tokens_map.json` 有就放进去。

```text
models/bge-m3/tokenizer.json
models/bge-m3/model.onnx
```

### 部署 bge-m3

本项目使用 Hugging Face 的 [Xenova/bge-m3](https://huggingface.co/Xenova/bge-m3) ONNX 导出版本。仓库里的 `onnx/model.onnx` 只有计算图，权重在旁边的 `onnx/model.onnx_data`（约 2.2 GB）。当前加载器把整个 ONNX 读进内存，读不到外置权重，所以部署时用自包含的 `onnx/model_quantized.onnx`，并保存为 `onnx/model.onnx`。

```bash
mkdir -p models/bge-m3/onnx
base=https://huggingface.co/Xenova/bge-m3/resolve/main
# 官方地址不可达时改用镜像：
# base=https://hf-mirror.com/Xenova/bge-m3/resolve/main

curl -fL --retry 3 "$base/tokenizer.json" \
  -o models/bge-m3/tokenizer.json
curl -fL --retry 3 "$base/config.json" \
  -o models/bge-m3/config.json
curl -fL --retry 3 "$base/tokenizer_config.json" \
  -o models/bge-m3/tokenizer_config.json
curl -fL --retry 3 "$base/special_tokens_map.json" \
  -o models/bge-m3/special_tokens_map.json
curl -fL --retry 3 "$base/onnx/model_quantized.onnx" \
  -o models/bge-m3/onnx/model.onnx
```

文件列表见 [Xenova/bge-m3](https://huggingface.co/Xenova/bge-m3/tree/main)。量化权重约 570 MB。`models/` 不进入版本库。

确认目录后，直接启动服务：

```bash
./build.sh
bin=./target/release/rust-embed-engine
"$bin" list --models-dir ./models
"$bin" serve \
  --host 127.0.0.1 \
  --port 11435 \
  --models-dir ./models \
  --preload bge-m3
```

另一个终端可检查模型是否已加载：

```bash
"$bin" ps
curl http://127.0.0.1:11435/v1/models
```

本地 `bge-m3` 可直接通过 `model: "bge-m3"` 使用。当前实现输出 dense 向量，固定使用 CLS 池化；不提供 BGE-M3 的 sparse 或 multi-vector 输出，也不会自动添加 query 前缀。

查找顺序：`--models-dir`，然后是可执行文件旁边的 `models/`，最后才是上面的在线缓存。同名时前面的优先。release 二进制在 `target/release/` 时，旁边的目录是 `target/release/models/`。`serve`、`pull`、`list`、`embed` 要使用同一份 `--models-dir`。

本地目录只做 dense 向量，池化固定是 CLS，没有 sparse 和 ColBERT。目录名不在内置目录里时，不会自动加 BGE 的 query 前缀。

```bash
"$bin" list --models-dir ./models
"$bin" serve --host 127.0.0.1 --port 11435 --models-dir ./models --preload bge-m3
"$bin" ps
```

默认只听 `127.0.0.1:11435`，没有鉴权。其他机器访问时把 `--host` 改成 `0.0.0.0`。最多常驻 2 个模型，空闲 600 秒卸载。`ps` 连接已经启动的 `serve` 读取 `api/ps`；端口不是默认值时加上同样的 `--host` 和 `--port`。

运行日志写到 stderr，不进 stdout。默认 `warn,rust_embed_engine=info`。`RUST_LOG=debug` 会多打批大小；`RUST_LOG=rust_embed_engine=debug` 只打开本服务的 debug。健康检查和模型列表不打请求日志。

用户级 systemd 单元是 `deploy/rust-embed-engine.service`。它监听 `127.0.0.1:11435`，预加载 `models/bge-m3`，日志进 journal。

```bash
mkdir -p ~/.config/systemd/user
ln -sfn "$PWD/deploy/rust-embed-engine.service" ~/.config/systemd/user/rust-embed-engine.service
systemctl --user daemon-reload
systemctl --user enable --now rust-embed-engine.service
journalctl --user -u rust-embed-engine.service -f
```

ONNX 会话线程数由 fastembed 按机器并行度设置。`intra_threads` 只用来限制本进程同时常驻的模型槽位。

## 给其他 agent

按 OpenAI embeddings 配置。Base URL 是 `http://127.0.0.1:11435/v1`，API key 不校验，模型名填目录名或内置名，例如 `bge-m3`。

```bash
curl http://127.0.0.1:11435/v1/embeddings \
  -H 'content-type: application/json' \
  -d '{"model":"bge-m3","input":["要检索的句子"],"input_type":"query"}'
```

检索用 `input_type: query`，文档入库用 `passage`。`encoding_format` 为 `float` 或 `base64`，`dimensions` 截断后重新归一化。Ollama 兼容入口是 `POST /api/embed`，body 为 `{"model":"bge-m3","input":"..."}`。可用模型看 `GET /v1/models`。

接口：

- `GET health`
- `GET v1/models`
- `POST v1/embeddings`
- `POST v1/rerank`
- `POST api/embed`
- `GET api/tags`
- `GET api/ps`

单次最多 256 条，每条最多 32 KiB，超出返回 413。队列满返回 429。
