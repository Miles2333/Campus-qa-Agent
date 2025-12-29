"""
混合检索模块
实现 BM25 + 向量检索的双路召回策略
"""

import os
import sys
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import logging

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.knowledge_base.vector_store import (
    EmbeddingModel, 
    create_vector_store, 
    SearchResult
)
from src.knowledge_base.bm25_index import BM25Index, BM25Result, KeywordExtractor
from src.knowledge_base.document_processor import DocumentProcessor, Chunk

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """检索结果"""
    content: str
    metadata: Dict
    score: float
    source: str  # 'bm25' / 'vector' / 'hybrid'
    chunk_id: str = ""


class HybridRetriever:
    """混合检索器 - BM25 + 向量检索"""
    
    def __init__(self, config: dict):
        self.config = config
        
        # 检索权重
        retrieval_config = config.get('retrieval', {}).get('hybrid', {})
        self.bm25_weight = retrieval_config.get('bm25_weight', 0.3)
        self.vector_weight = retrieval_config.get('vector_weight', 0.7)
        self.top_k = config.get('retrieval', {}).get('top_k', 5)
        
        # 初始化组件
        self.embedding_model = EmbeddingModel(config.get('embedding', {}))
        self.vector_store = create_vector_store(
            config.get('knowledge_base', {}).get('vector_store', {})
        )
        self.bm25_index = BM25Index({
            'persist_directory': os.path.join(
                config.get('knowledge_base', {}).get('vector_store', {}).get('persist_directory', './data/vector_db'),
                'bm25'
            )
        })
        self.keyword_extractor = KeywordExtractor()
        
        # 重排序
        self.rerank_enabled = config.get('retrieval', {}).get('rerank', {}).get('enabled', False)
        self.reranker = None
        
        logger.info(f"HybridRetriever initialized (BM25: {self.bm25_weight}, Vector: {self.vector_weight})")
    
    def build_index(self, chunks: List[Chunk]):
        """构建索引"""
        if not chunks:
            logger.warning("No chunks to index")
            return
        
        # 准备数据
        documents = [chunk.content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        ids = [chunk.chunk_id for chunk in chunks]
        
        # 构建BM25索引
        logger.info("Building BM25 index...")
        self.bm25_index.build_index(documents, metadatas)
        
        # 生成向量并构建向量索引
        logger.info("Generating embeddings...")
        embeddings = self.embedding_model.embed(documents)
        
        logger.info("Building vector index...")
        self.vector_store.add_documents(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        
        logger.info(f"Index built: {len(chunks)} chunks")
    
    def retrieve(
        self, 
        query: str, 
        top_k: int = None,
        use_bm25: bool = True,
        use_vector: bool = True,
        filter_dict: Dict = None
    ) -> List[RetrievalResult]:
        """混合检索"""
        top_k = top_k or self.top_k
        results = []
        
        # BM25检索
        bm25_results = []
        if use_bm25:
            # 提取关键词增强检索
            category, keywords = self.keyword_extractor.extract(query)
            if keywords:
                bm25_results = self.bm25_index.search_with_keywords(query, keywords, top_k * 2)
            else:
                bm25_results = self.bm25_index.search(query, top_k * 2)
            
            logger.debug(f"BM25 returned {len(bm25_results)} results")
        
        # 向量检索
        vector_results = []
        if use_vector:
            query_embedding = self.embedding_model.embed_query(query)
            vector_results = self.vector_store.search(query_embedding, top_k * 2, filter_dict)
            
            logger.debug(f"Vector search returned {len(vector_results)} results")
        
        # 混合排序
        results = self._hybrid_merge(bm25_results, vector_results, top_k)
        
        # 重排序
        if self.rerank_enabled and results:
            results = self._rerank(query, results)
        
        return results[:top_k]
    
    def _hybrid_merge(
        self, 
        bm25_results: List[BM25Result],
        vector_results: List[SearchResult],
        top_k: int
    ) -> List[RetrievalResult]:
        """混合排序 - RRF (Reciprocal Rank Fusion)"""
        
        # 使用RRF算法合并结果
        k = 60  # RRF常数
        scores = {}  # content -> (score, metadata, source)
        
        # 处理BM25结果
        for rank, result in enumerate(bm25_results):
            content_key = result.content[:100]  # 使用内容前100字符作为key
            rrf_score = 1 / (k + rank + 1) * self.bm25_weight
            
            if content_key in scores:
                scores[content_key] = (
                    scores[content_key][0] + rrf_score,
                    result.metadata,
                    result.content,
                    'hybrid'
                )
            else:
                scores[content_key] = (rrf_score, result.metadata, result.content, 'bm25')
        
        # 处理向量检索结果
        for rank, result in enumerate(vector_results):
            content_key = result.content[:100]
            rrf_score = 1 / (k + rank + 1) * self.vector_weight
            
            if content_key in scores:
                scores[content_key] = (
                    scores[content_key][0] + rrf_score,
                    result.metadata,
                    result.content,
                    'hybrid'
                )
            else:
                scores[content_key] = (rrf_score, result.metadata, result.content, 'vector')
        
        # 排序并返回
        sorted_results = sorted(scores.items(), key=lambda x: x[1][0], reverse=True)
        
        results = []
        for _, (score, metadata, content, source) in sorted_results[:top_k]:
            results.append(RetrievalResult(
                content=content,
                metadata=metadata,
                score=score,
                source=source
            ))
        
        return results
    
    def _rerank(self, query: str, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """重排序"""
        try:
            if self.reranker is None:
                from sentence_transformers import CrossEncoder
                model_name = self.config.get('retrieval', {}).get('rerank', {}).get(
                    'model', 'BAAI/bge-reranker-base'
                )
                self.reranker = CrossEncoder(model_name)
            
            # 准备输入
            pairs = [(query, r.content) for r in results]
            
            # 计算重排序分数
            rerank_scores = self.reranker.predict(pairs)
            
            # 更新分数并排序
            for i, score in enumerate(rerank_scores):
                results[i].score = float(score)
            
            results.sort(key=lambda x: x.score, reverse=True)
            
        except Exception as e:
            logger.warning(f"Reranking failed: {e}")
        
        return results
    
    def get_context(self, query: str, top_k: int = None) -> str:
        """获取检索上下文（用于LLM）"""
        results = self.retrieve(query, top_k)
        
        if not results:
            return "未找到相关信息。"
        
        context_parts = []
        for i, result in enumerate(results, 1):
            source = result.metadata.get('source', '未知来源')
            title = result.metadata.get('title', '')
            
            context_parts.append(f"【参考{i}】{title}")
            context_parts.append(f"来源：{source}")
            context_parts.append(f"内容：{result.content}")
            context_parts.append("")
        
        return "\n".join(context_parts)
    
    def get_stats(self) -> Dict:
        """获取索引统计信息"""
        return {
            'vector_count': self.vector_store.count(),
            'bm25_count': self.bm25_index.count(),
            'bm25_weight': self.bm25_weight,
            'vector_weight': self.vector_weight,
            'rerank_enabled': self.rerank_enabled
        }


class MultiStageRetriever:
    """多阶段检索器 - 粗筛 + 精排"""
    
    def __init__(self, config: dict):
        self.config = config
        self.hybrid_retriever = HybridRetriever(config)
        
        # 第一阶段：粗筛
        self.first_stage_k = config.get('retrieval', {}).get('first_stage_k', 20)
        # 第二阶段：精排
        self.second_stage_k = config.get('retrieval', {}).get('top_k', 5)
    
    def retrieve(self, query: str) -> List[RetrievalResult]:
        """多阶段检索"""
        # 第一阶段：快速粗筛（只用BM25）
        coarse_results = self.hybrid_retriever.retrieve(
            query, 
            top_k=self.first_stage_k,
            use_bm25=True,
            use_vector=False
        )
        
        # 第二阶段：精确检索（用向量）
        fine_results = self.hybrid_retriever.retrieve(
            query,
            top_k=self.second_stage_k,
            use_bm25=True,
            use_vector=True
        )
        
        return fine_results


class ContextualRetriever:
    """上下文检索器 - 支持多轮对话"""
    
    def __init__(self, config: dict):
        self.config = config
        self.hybrid_retriever = HybridRetriever(config)
        self.conversation_history = []
    
    def retrieve_with_context(
        self, 
        query: str, 
        history: List[Dict] = None
    ) -> List[RetrievalResult]:
        """带上下文的检索"""
        # 构建增强查询
        enhanced_query = self._build_enhanced_query(query, history)
        
        # 检索
        results = self.hybrid_retriever.retrieve(enhanced_query)
        
        return results
    
    def _build_enhanced_query(self, query: str, history: List[Dict] = None) -> str:
        """构建增强查询"""
        if not history:
            return query
        
        # 提取历史对话中的关键信息
        context_keywords = []
        for turn in history[-3:]:  # 只看最近3轮
            if 'user' in turn:
                # 简单提取：取历史问题中的名词
                context_keywords.extend(turn['user'].split()[:5])
        
        if context_keywords:
            return f"{query} {' '.join(set(context_keywords))}"
        
        return query


if __name__ == "__main__":
    import yaml
    
    # 加载配置
    config_path = os.path.join(os.path.dirname(__file__), '../../config/config.yaml')
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    else:
        config = {
            'embedding': {'provider': 'local'},
            'knowledge_base': {
                'vector_store': {
                    'type': 'chroma',
                    'persist_directory': './data/vector_db'
                }
            },
            'retrieval': {
                'hybrid': {'bm25_weight': 0.3, 'vector_weight': 0.7},
                'top_k': 5
            }
        }
    
    # 创建检索器
    retriever = HybridRetriever(config)
    
    # 测试
    print("HybridRetriever initialized")
    print(f"Stats: {retriever.get_stats()}")
