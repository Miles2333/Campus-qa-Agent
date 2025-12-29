"""
QA Agent 核心模块
实现问答逻辑、置信度评估、对话管理
"""

import os
import sys
import json
import time
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import logging

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.agent.prompts import (
    build_qa_prompt, 
    build_no_answer_response,
    build_clarification_prompt,
    CONFIDENCE_WARNING,
    OutputFormatter
)
from src.retriever.hybrid_retriever import HybridRetriever, RetrievalResult

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Message:
    """对话消息"""
    role: str  # 'user' / 'assistant' / 'system'
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict = field(default_factory=dict)


@dataclass
class AgentResponse:
    """Agent响应"""
    answer: str
    confidence: float
    sources: List[str]
    need_human: bool = False
    retrieval_results: List[RetrievalResult] = field(default_factory=list)
    processing_time: float = 0.0


class LLMClient:
    """LLM客户端封装"""
    
    def __init__(self, config: dict):
        self.config = config
        self.provider = config.get('provider', 'openai')
        self.model = config.get('model', 'gpt-3.5-turbo')
        self.temperature = config.get('temperature', 0.3)
        self.max_tokens = config.get('max_tokens', 1024)
        self._client = None
    
    def _init_client(self):
        """初始化客户端"""
        if self._client is not None:
            return
        
        if self.provider == 'openai':
            from openai import OpenAI
            self._client = OpenAI(
                api_key=self.config.get('api_key'),
                base_url=self.config.get('api_base')
            )
        elif self.provider == 'zhipu':
            from zhipuai import ZhipuAI
            self._client = ZhipuAI(api_key=self.config.get('api_key'))
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    def chat(self, messages: List[Dict]) -> str:
        """对话"""
        self._init_client()
        
        try:
            if self.provider == 'openai':
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens
                )
                return response.choices[0].message.content
            elif self.provider == 'zhipu':
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens
                )
                return response.choices[0].message.content
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            raise
    
    def chat_stream(self, messages: List[Dict]):
        """流式对话"""
        self._init_client()
        
        if self.provider == 'openai':
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True
            )
            for chunk in response:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content


class QAAgent:
    """校园问答Agent"""
    
    def __init__(self, config: dict):
        self.config = config
        agent_config = config.get('agent', {})
        
        # 配置
        self.confidence_threshold = agent_config.get('confidence_threshold', 0.7)
        self.max_turns = agent_config.get('max_turns', 10)
        self.use_few_shot = agent_config.get('use_few_shot', True)
        
        # 组件
        self.llm = LLMClient(config.get('llm', {}))
        self.retriever = HybridRetriever(config)
        
        # 对话历史
        self.conversations: Dict[str, List[Message]] = {}
        
        logger.info("QAAgent initialized")
    
    def answer(
        self, 
        question: str, 
        conversation_id: str = None,
        stream: bool = False
    ) -> AgentResponse:
        """回答问题"""
        start_time = time.time()
        
        # 1. 检索相关文档
        retrieval_results = self.retriever.retrieve(question)
        
        # 2. 构建上下文
        context = self._build_context(retrieval_results)
        
        # 3. 评估置信度
        confidence = self._estimate_confidence(question, retrieval_results)
        
        # 4. 判断是否需要转人工
        need_human = confidence < self.confidence_threshold
        
        # 5. 生成回答
        if not retrieval_results:
            answer = build_no_answer_response(question)
        else:
            answer = self._generate_answer(question, context, stream)
            
            # 低置信度时添加警告
            if confidence < 0.8:
                answer += "\n\n" + CONFIDENCE_WARNING
        
        # 6. 提取来源
        sources = list(set(
            r.metadata.get('source', '') or r.metadata.get('title', '')
            for r in retrieval_results
            if r.metadata.get('source') or r.metadata.get('title')
        ))
        
        # 7. 保存对话历史
        if conversation_id:
            self._save_to_history(conversation_id, question, answer)
        
        processing_time = time.time() - start_time
        
        return AgentResponse(
            answer=answer,
            confidence=confidence,
            sources=sources[:3],
            need_human=need_human,
            retrieval_results=retrieval_results,
            processing_time=processing_time
        )
    
    def _build_context(self, results: List[RetrievalResult]) -> str:
        """构建LLM上下文"""
        if not results:
            return "未找到相关参考资料。"
        
        context_parts = []
        for i, result in enumerate(results, 1):
            title = result.metadata.get('title', '未知')
            source = result.metadata.get('source', '未知来源')
            chunk_type = result.metadata.get('chunk_type', 'content')
            
            context_parts.append(f"【参考资料{i}】")
            context_parts.append(f"标题：{title}")
            context_parts.append(f"类型：{chunk_type}")
            context_parts.append(f"内容：{result.content}")
            context_parts.append(f"来源：{source}")
            context_parts.append("")
        
        return "\n".join(context_parts)
    
    def _estimate_confidence(
        self, 
        question: str, 
        results: List[RetrievalResult]
    ) -> float:
        """评估置信度"""
        if not results:
            return 0.0
        
        # 基于检索分数计算置信度
        scores = [r.score for r in results]
        max_score = max(scores)
        avg_score = sum(scores) / len(scores)
        
        # 综合评估
        # 1. 最高分权重60%
        # 2. 平均分权重30%
        # 3. 结果数量权重10%
        count_factor = min(len(results) / 5, 1.0)  # 5个以上结果满分
        
        confidence = (
            max_score * 0.6 +
            avg_score * 0.3 +
            count_factor * 0.1
        )
        
        # 归一化到0-1
        confidence = min(max(confidence, 0.0), 1.0)
        
        return confidence
    
    def _generate_answer(
        self, 
        question: str, 
        context: str, 
        stream: bool = False
    ) -> str:
        """生成回答"""
        # 构建Prompt
        prompt = build_qa_prompt(
            question=question,
            context=context,
            use_few_shot=self.use_few_shot
        )
        
        messages = [
            {"role": "user", "content": prompt}
        ]
        
        if stream:
            # 流式返回（用于Web界面）
            return self.llm.chat_stream(messages)
        else:
            return self.llm.chat(messages)
    
    def _save_to_history(
        self, 
        conversation_id: str, 
        question: str, 
        answer: str
    ):
        """保存对话历史"""
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = []
        
        history = self.conversations[conversation_id]
        
        # 限制历史长度
        if len(history) >= self.max_turns * 2:
            history = history[-self.max_turns * 2:]
        
        history.append(Message(role='user', content=question))
        history.append(Message(role='assistant', content=answer))
        
        self.conversations[conversation_id] = history
    
    def get_history(self, conversation_id: str) -> List[Message]:
        """获取对话历史"""
        return self.conversations.get(conversation_id, [])
    
    def clear_history(self, conversation_id: str):
        """清空对话历史"""
        if conversation_id in self.conversations:
            del self.conversations[conversation_id]
    
    def handle_feedback(
        self, 
        conversation_id: str,
        question: str,
        answer: str,
        is_helpful: bool,
        comment: str = ""
    ) -> Dict:
        """处理用户反馈"""
        feedback_data = {
            'conversation_id': conversation_id,
            'question': question,
            'answer': answer,
            'is_helpful': is_helpful,
            'comment': comment,
            'timestamp': datetime.now().isoformat()
        }
        
        # 保存反馈（后续由FeedbackManager处理）
        return feedback_data


class MockLLMClient:
    """模拟LLM客户端（用于测试）"""
    
    def __init__(self, config: dict = None):
        self.config = config or {}
    
    def chat(self, messages: List[Dict]) -> str:
        """模拟回答"""
        question = messages[-1]['content'] if messages else ""
        
        if '奖学金' in question:
            return """根据参考资料，奖学金申请需要以下材料：

**一、基本材料**
1. 《奖学金申请审批表》
2. 学生证复印件
3. 身份证复印件

**二、成绩证明**
1. 上一学年成绩单（需教务处盖章）
2. GPA或排名证明

**三、其他材料**
1. 获奖证书复印件
2. 科研成果证明（如有）

📎 信息来源：学工处通知"""
        
        return "感谢您的提问！根据参考资料，这是一个测试回答。"
    
    def chat_stream(self, messages: List[Dict]):
        """模拟流式回答"""
        response = self.chat(messages)
        for char in response:
            yield char


class LocalQAAgent(QAAgent):
    """本地测试版Agent（不依赖在线API）"""
    
    def __init__(self, config: dict):
        super().__init__(config)
        # 使用模拟LLM
        self.llm = MockLLMClient(config.get('llm', {}))


if __name__ == "__main__":
    import yaml
    
    # 加载配置
    config_path = os.path.join(os.path.dirname(__file__), '../../config/config.yaml')
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    else:
        config = {
            'llm': {'provider': 'openai', 'model': 'gpt-3.5-turbo'},
            'agent': {'confidence_threshold': 0.7}
        }
    
    # 创建本地测试Agent
    agent = LocalQAAgent(config)
    
    # 测试问答
    test_questions = [
        "奖学金申请需要什么材料？",
        "图书馆开放时间是什么？",
        "如何选课？"
    ]
    
    for q in test_questions:
        print(f"\n{'='*50}")
        print(f"问题：{q}")
        print(f"{'='*50}")
        
        response = agent.answer(q)
        print(f"回答：{response.answer[:200]}...")
        print(f"置信度：{response.confidence:.2f}")
        print(f"需要人工：{response.need_human}")
        print(f"耗时：{response.processing_time:.2f}s")
