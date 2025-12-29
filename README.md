# 🎓 校园智能答疑 Agent

基于 RAG（检索增强生成）技术的校园智能问答系统，实现 7×24 小时自动答疑服务。

## 📁 项目结构

```
campus_qa_agent/
├── config/
│   └── config.yaml          # 配置文件
├── data/
│   ├── raw/                  # 原始爬取数据
│   ├── processed/            # 处理后的数据
│   └── faq/                  # FAQ问答对
├── src/
│   ├── crawler/              # 数据爬取模块
│   │   └── school_crawler.py
│   ├── knowledge_base/       # 知识库模块
│   │   ├── document_processor.py
│   │   ├── vector_store.py
│   │   └── bm25_index.py
│   ├── retriever/            # 检索模块
│   │   └── hybrid_retriever.py
│   ├── agent/                # Agent核心模块
│   │   ├── qa_agent.py
│   │   └── prompts.py
│   └── feedback/             # 反馈监控模块
│       └── feedback_manager.py
├── web/
│   └── app.py                # Web界面
├── tests/                    # 测试用例
├── requirements.txt
└── main.py                   # 主入口
```

## 🚀 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 配置 API Key
编辑 `config/config.yaml`，填入你的 OpenAI API Key 或其他 LLM 的 API Key。

### 3. 构建知识库
```bash
python main.py --build-kb
```

### 4. 启动服务
```bash
python main.py --serve
# 或启动 Web 界面
python web/app.py
```

## ✨ 核心特性

- **双路召回策略**：BM25 关键词匹配 + 语义向量检索，综合排序提升召回准确率
- **Chunk 分层存储**：政策原文 / 摘要 / FAQ 多粒度知识存储
- **Prompt 工程优化**：Few-shot 示例 + 结构化输出格式
- **置信度机制**：低置信度自动转人工，避免错误答复
- **反馈闭环**：用户评价收集 + Badcase 监控分析

## 📊 效果指标

| 指标 | 目标值 |
|------|--------|
| 答疑准确率 | > 90% |
| 响应时间 | < 3s |
| 用户满意度 | > 85% |
