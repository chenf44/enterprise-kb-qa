# 企业知识库问答（RAG）

一套可以在自己电脑或内网服务器上运行的知识库问答系统：把文档放进文件夹，入库后在网页里提问，回答只依据文档内容并标注出处。

默认使用本地 Ollama 模型，数据不出本机；模型接口按 OpenAI 兼容格式编写，改三行配置就能换成公司内部模型平台或商用 API。

每个设计决定的理由、开发步骤和遇到的问题记录在 [项目日志](docs/project-log.md) 里。

## 一、快速开始

需要 Python 3.10 及以上。

### 1. 安装依赖

```bash
git clone https://github.com/chenf44/enterprise-kb-qa.git
cd enterprise-kb-qa
python -m venv .venv
source .venv/bin/activate          # Windows 用：.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 准备本地模型

安装 [Ollama](https://ollama.com) 并启动，然后下载两个模型：

```bash
ollama pull qwen2.5:7b     # 生成答案，约 5GB，建议 16GB 内存
ollama pull bge-m3         # 向量模型，约 1GB，中英文都支持
```

电脑配置不够时，可以把 `config.yaml` 里的 `llm.model` 换成更小的模型；想要更好的效果就换更大的。

### 3. 入库并启动

```bash
python -m kbqa.ingest      # 把 data/docs 里的文档切分、向量化、建索引
python -m kbqa.server      # 启动后浏览器打开 http://127.0.0.1:8000
```

页面右上角可以切换“当前身份”。用“普通员工”问“堡垒机应急账号怎么启用？”会被拒答，切到“IT 运维”就能答出来，这就是权限过滤的效果。

### 没装模型，想先看看流程

项目自带一个模拟模型服务，可以先把流程跑通（它的回答只是把资料原文贴出来，不代表真实效果）：

```bash
python tests/mock_server.py --port 11500          # 终端一

# 终端二（Windows 用 set 代替 export）
export KBQA_LLM_BASE_URL=http://127.0.0.1:11500/v1
export KBQA_EMBEDDING_BASE_URL=http://127.0.0.1:11500/v1
export KBQA_MIN_VECTOR_SCORE=0     # 模拟向量的相似度没有参考意义，关掉拒答阈值
python -m kbqa.ingest --rebuild
python -m kbqa.server
```

改回真实模型时，新开一个终端（不带上面这些环境变量），再执行一次 `python -m kbqa.ingest --rebuild`。

## 二、换成自己的文档

把文件放进 `data/docs/`（支持 `.md`、`.txt`、`.docx`、`.pdf`，可以建子文件夹），再运行 `python -m kbqa.ingest`。入库是增量的：只处理新增和改过的文件，删掉的文件会从索引里移除。

每篇文档建议带上元数据。Markdown 和文本文件写在开头：

```markdown
---
title: VPN 接入指南
owner: IT 服务台
updated: 2026-10-15
access: [all]
---
```

Word 和 PDF 文件则在旁边放一个同名的 `.meta.yaml`，例如 `手册.pdf.meta.yaml`，内容相同（不需要 `---`）。

| 字段 | 作用 |
| --- | --- |
| `title` | 显示在引用来源里；不写则取第一个一级标题或文件名 |
| `owner` | 文档负责人，回答有问题时知道找谁改 |
| `updated` | 更新日期；两份文档说法冲突时，模型以较新的为准 |
| `access` | 哪些用户组能看到。`[all]` 表示所有人，`[it]` 表示只有 it 组 |

注意事项：

- 没写 `access` 的文档按 `config.yaml` 里的 `default_access` 处理，默认是所有人可见。正式使用时建议改成 `[]`，让未标注的文档默认不可见。
- 入库前先清理过期、重复、互相矛盾的文档。检索到过期内容是答错的最常见原因，这一步工具替代不了。
- 扫描版 PDF 没有文字层，提取不到内容，需要先做文字识别。
- 文档用标题分好层级效果最好，系统是按标题切分的。

## 三、换模型服务

修改 `config.yaml` 里的 `llm` 和 `embedding` 两段，或者用环境变量覆盖（密钥建议走环境变量，不要写进文件）：

```bash
export KBQA_LLM_BASE_URL=https://你的模型服务地址/v1
export KBQA_LLM_API_KEY=你的密钥
export KBQA_LLM_MODEL=模型名
```

向量模型同理，变量名把 `LLM` 换成 `EMBEDDING`。大模型和向量模型可以分开：例如向量模型留在本地，只有生成答案走外部服务。

两点提醒：

- **换了向量模型必须重建索引**：`python -m kbqa.ingest --rebuild`。
- 使用外部服务时，每次提问都会把检索到的文档片段发送出去。接入真实公司文档前，请先确认这符合公司的数据安全规定。

## 四、评测

评测集在 `eval/eval_set.jsonl`，一行一题，分三类：应当答得出的、该身份无权查看的、知识库里根本没有的。

```bash
python -m kbqa.evaluate                   # 只评检索，不调用大模型，几秒钟
python -m kbqa.evaluate --mode keyword    # 对比不同检索方式：hybrid / vector / keyword
python -m kbqa.evaluate --with-answers    # 连同大模型的回答一起评，较慢
```

混合检索有两种融合方式，可以用评测对比：

```bash
python -m kbqa.evaluate --fusion rrf      # 按名次融合
python -m kbqa.evaluate --fusion score    # 按分数加权融合
```

某个问题答得不对时，先用检索诊断定位原因。它不调用大模型，分别列出向量、关键词、混合三种方式排出的片段和分数：

```bash
python -m kbqa.search "公司电脑丢了要怎么处理？"
```

每次改动（换模型、调切分长度、开重排）前后各跑一次，用数字判断是变好还是变差。换成自己的文档后，要同步把评测集换成自己业务里的真实问题，50 到 100 题比较合适。

示例数据上只用关键词检索的基线（交付前实测）：答案文档排第 1 的有 23/26 题，排进前 5 的有 25/26 题，权限泄漏 0 题。没召回的那题是“公司电脑丢了要怎么处理？”：文档里写的是“设备丢失”，字面对不上，这正是向量检索要补的地方。

## 五、几个设计决定和理由

| 做法 | 理由 |
| --- | --- |
| 按标题切分，而不是按固定字数 | 固定字数会把一条规则拦腰切断，模型拿到半句话容易答错 |
| 向量 + 关键词混合检索 | 系统名、报错码、分机号这类精确词，向量检索容易漏；同义表达则要靠向量 |
| 权限在检索阶段过滤 | 无权查看的片段不参与打分，也就不可能进入模型的上下文。靠提示词让模型“别说”不可靠 |
| 检索不到就拒答 | 相似度低于阈值直接拒答，不调用大模型；提示词也要求资料不足时拒答 |
| 回答必须标注出处 | 用户可以点开核对原文，这是知识库问答可信的基础 |
| 记录未答出和被点踩的问题 | 页面右上角的“待补充清单”就是知识库的缺口清单 |
| 用 SQLite 加内存检索，不用向量数据库 | 几万个片段以内足够快，少一个要部署和维护的服务。数据量大了再换，只需改 `store.py` 和 `retriever.py` |
| 重排默认关闭 | 先拿到基线分数。评测发现“召回了但排在后面”时，再在 `config.yaml` 把 `rerank.mode` 打开 |

## 六、目录结构

```
enterprise-kb-qa/
├── config.yaml            配置：模型、检索参数、用户组
├── data/docs/             文档目录（现在是 10 篇模拟的 IT 支持文档）
├── docs/project-log.md    项目日志：每个决策的理由、步骤和遇到的问题
├── eval/eval_set.jsonl    评测集（30 题）
├── kbqa/
│   ├── loader.py          读取文件和元数据
│   ├── chunker.py         按标题切分
│   ├── ingest.py          入库脚本（增量）
│   ├── store.py           SQLite 存储：片段、向量、日志、反馈
│   ├── retriever.py       权限过滤、混合检索、融合、重排
│   ├── pipeline.py        问答主流程和提示词
│   ├── llm.py             模型接口客户端
│   ├── evaluate.py        评测脚本
│   ├── search.py          检索诊断（不调用大模型）
│   ├── server.py          网页和接口服务
│   └── static/index.html  网页界面
└── tests/
    ├── mock_server.py     模拟模型服务
    └── smoke_test.py      冒烟测试：python tests/smoke_test.py
```

## 七、目前的限制

这是可以运行的起步版本，不是可以直接上生产的成品。正式使用前至少要处理：

1. **身份认证**。现在的“当前身份”是页面上自己选的，只为演示权限过滤。正式使用时用户组必须来自登录身份（单点登录或飞书），不能由前端传入。
2. **接口没有鉴权**。服务默认只监听本机（127.0.0.1）。要给其他人用，需要先加登录，再改 `server.host`。“待补充清单”会显示所有人的提问，同样需要限制为管理员可见。
3. **拒答阈值需要校准**。`min_vector_score: 0.3` 是起始值，不同向量模型的分数分布不一样。跑评测时如果提示“有应答题被阈值拒答”，就调低；如果无关问题没被拦住，就调高。
4. **表格和图片**。Markdown 表格按原文处理，可以回答；Word 里的表格、PDF 里的复杂表格和所有图片目前不会被提取。
5. **评测的关键信息匹配是粗筛**。命中关键词不代表表述完全正确，需要定期人工抽查。

## 八、下一步：接入飞书

`pipeline.py` 里的 `QAPipeline.answer()` 和接口 `POST /api/ask_sync` 就是为机器人准备的：飞书把用户消息推送过来，调用它拿到答案和来源，再回复消息卡片。用户身份从飞书事件里取，映射到用户组，这样第七节的第 1 点也一并解决。
