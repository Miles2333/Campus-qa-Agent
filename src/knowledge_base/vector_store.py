"""
向量存储模块
基于 ChromaDB / FAISS 实现向量检索
"""

import os
import json
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 全局缓存 Embedding 模型（避免重复加载）
_embedding_model_cache = {}

# 尝试导入向量数据库
try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    logger.warning("ChromaDB not available")

try:
    import faiss
    import numpy as np
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("FAISS not available")


@dataclass
class SearchResult:
    """检索结果"""
    content: str
    metadata: Dict
    score: float
    chunk_id: str = ""


class EmbeddingModel:
    """Embedding模型封装"""
    
    def __init__(self, config: dict = None):
        self.config = config or {}
        # 默认使用本地模型，除非明确配置了 openai 且有 api_key
        provider = self.config.get('provider', 'local')
        api_key = self.config.get('api_key', '')
        # 如果没有有效的 api_key，强制使用本地模型
        if provider == 'openai' and (not api_key or api_key == 'your-api-key-here'):
            provider = 'local'
            logger.info("No valid API key found, using local embedding model")
        self.provider = provider
        self.model_name = self.config.get('local_model', 'BAAI/bge-small-zh-v1.5')
        self._model = None
    
    def _load_model(self):
        """延迟加载模型（使用全局缓存）"""
        if self._model is not None:
            return
        
        # 检查全局缓存
        cache_key = f"{self.provider}_{self.model_name}"
        if cache_key in _embedding_model_cache:
            self._model = _embedding_model_cache[cache_key]
            if self.provider == 'openai':
                self._client = _embedding_model_cache.get(f"{cache_key}_client")
            logger.info(f"Using cached embedding model: {cache_key}")
            return
        
        if self.provider == 'openai':
            from openai import OpenAI
            self._client = OpenAI(
                api_key=self.config.get('api_key'),
                base_url=self.config.get('api_base')
            )
            self._model = self.config.get('model', 'text-embedding-ada-002')
            _embedding_model_cache[f"{cache_key}_client"] = self._client
        else:
            # 使用本地模型
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
        
        # 存入全局缓存
        _embedding_model_cache[cache_key] = self._model
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        """获取文本向量"""
        self._load_model()
        
        if self.provider == 'openai':
            response = self._client.embeddings.create(
                model=self._model,
                input=texts
            )
            return [item.embedding for item in response.data]
        else:
            embeddings = self._model.encode(texts, show_progress_bar=True)
            return embeddings.tolist()
    
    def embed_query(self, query: str) -> List[float]:
        """获取查询向量"""
        return self.embed([query])[0]


class ChromaVectorStore:
    """基于ChromaDB的向量存储"""
    
    def __init__(self, config: dict = None):
        if not CHROMA_AVAILABLE:
            raise ImportError("ChromaDB is not installed. Run: pip install chromadb")
        
        self.config = config or {}
        self.persist_directory = self.config.get('persist_directory', './data/vector_db')
        self.collection_name = self.config.get('collection_name', 'campus_qa')
        
        os.makedirs(self.persist_directory, exist_ok=True)
        
        # 初始化客户端
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        logger.info(f"ChromaDB initialized at {self.persist_directory}")
    
    def add_documents(
        self,
        documents: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict] = None,
        ids: List[str] = None
    ):
        """添加文档到向量库"""
        if not documents:
            return
        
        # 生成ID
        if ids is None:
            import hashlib
            ids = [hashlib.md5(doc.encode()).hexdigest()[:12] for doc in documents]
        
        # 处理元数据（ChromaDB不支持嵌套结构）
        if metadatas:
            processed_metadatas = []
            for meta in metadatas:
                processed = {}
                for k, v in meta.items():
                    if isinstance(v, (list, dict)):
                        processed[k] = json.dumps(v, ensure_ascii=False)
                    elif v is not None:
                        processed[k] = str(v)
                processed_metadatas.append(processed)
            metadatas = processed_metadatas
        
        # 分批添加（ChromaDB有批次限制）
        batch_size = 100
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i + batch_size]
            batch_embeddings = embeddings[i:i + batch_size]
            batch_ids = ids[i:i + batch_size]
            batch_metadatas = metadatas[i:i + batch_size] if metadatas else None
            
            self.collection.add(
                documents=batch_docs,
                embeddings=batch_embeddings,
                metadatas=batch_metadatas,
                ids=batch_ids
            )
        
        logger.info(f"Added {len(documents)} documents to ChromaDB")
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_dict: Dict = None
    ) -> List[SearchResult]:
        """向量检索"""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_dict
        )
        
        search_results = []
        if results and results['documents']:
            for i, doc in enumerate(results['documents'][0]):
                metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                distance = results['distances'][0][i] if results['distances'] else 0
                # 将距离转换为相似度分数（余弦距离）
                score = 1 - distance
                
                search_results.append(SearchResult(
                    content=doc,
                    metadata=metadata,
                    score=score,
                    chunk_id=results['ids'][0][i] if results['ids'] else ""
                ))
        
        return search_results
    
    def delete(self, ids: List[str] = None, where: Dict = None):
        """删除文档"""
        if ids:
            self.collection.delete(ids=ids)
        elif where:
            self.collection.delete(where=where)
    
    def count(self) -> int:
        """获取文档数量"""
        return self.collection.count()
    
    def clear(self):
        """清空集合"""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )


class FAISSVectorStore:
    """基于FAISS的向量存储"""
    
    def __init__(self, config: dict = None):
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS is not installed. Run: pip install faiss-cpu")
        
        self.config = config or {}
        self.persist_directory = self.config.get('persist_directory', './data/vector_db')
        self.index_file = os.path.join(self.persist_directory, 'faiss.index')
        self.metadata_file = os.path.join(self.persist_directory, 'metadata.json')
        
        os.makedirs(self.persist_directory, exist_ok=True)
        
        self.index = None
        self.documents = []
        self.metadatas = []
        self.ids = []
        self.dimension = None
        
        # 尝试加载已有索引
        self._load()
        
        logger.info(f"FAISS initialized at {self.persist_directory}")
    
    def _load(self):
        """加载索引"""
        if os.path.exists(self.index_file) and os.path.exists(self.metadata_file):
            self.index = faiss.read_index(self.index_file)
            with open(self.metadata_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.documents = data.get('documents', [])
                self.metadatas = data.get('metadatas', [])
                self.ids = data.get('ids', [])
                self.dimension = data.get('dimension')
            logger.info(f"Loaded FAISS index with {len(self.documents)} documents")
    
    def _save(self):
        """保存索引"""
        if self.index is not None:
            faiss.write_index(self.index, self.index_file)
            with open(self.metadata_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'documents': self.documents,
                    'metadatas': self.metadatas,
                    'ids': self.ids,
                    'dimension': self.dimension
                }, f, ensure_ascii=False)
    
    def add_documents(
        self,
        documents: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict] = None,
        ids: List[str] = None
    ):
        """添加文档"""
        if not documents:
            return
        
        embeddings_array = np.array(embeddings).astype('float32')
        
        # 初始化索引
        if self.index is None:
            self.dimension = embeddings_array.shape[1]
            self.index = faiss.IndexFlatIP(self.dimension)  # 内积（用于余弦相似度）
        
        # 归一化向量（用于余弦相似度）
        faiss.normalize_L2(embeddings_array)
        
        # 添加向量
        self.index.add(embeddings_array)
        
        # 生成ID
        if ids is None:
            import hashlib
            ids = [hashlib.md5(doc.encode()).hexdigest()[:12] for doc in documents]
        
        # 存储文档和元数据
        self.documents.extend(documents)
        self.metadatas.extend(metadatas or [{}] * len(documents))
        self.ids.extend(ids)
        
        # 保存
        self._save()
        
        logger.info(f"Added {len(documents)} documents to FAISS")
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_dict: Dict = None
    ) -> List[SearchResult]:
        """向量检索"""
        if self.index is None or self.index.ntotal == 0:
            return []
        
        query_array = np.array([query_embedding]).astype('float32')
        faiss.normalize_L2(query_array)
        
        # 搜索
        scores, indices = self.index.search(query_array, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            
            # 简单的元数据过滤
            if filter_dict:
                meta = self.metadatas[idx]
                match = all(meta.get(k) == v for k, v in filter_dict.items())
                if not match:
                    continue
            
            results.append(SearchResult(
                content=self.documents[idx],
                metadata=self.metadatas[idx],
                score=float(score),
                chunk_id=self.ids[idx]
            ))
        
        return results
    
    def count(self) -> int:
        """获取文档数量"""
        return len(self.documents)
    
    def clear(self):
        """清空索引"""
        self.index = None
        self.documents = []
        self.metadatas = []
        self.ids = []
        
        if os.path.exists(self.index_file):
            os.remove(self.index_file)
        if os.path.exists(self.metadata_file):
            os.remove(self.metadata_file)


def create_vector_store(config: dict) -> 'ChromaVectorStore | FAISSVectorStore':
    """创建向量存储实例"""
    store_type = config.get('type', 'chroma')
    
    if store_type == 'chroma' and CHROMA_AVAILABLE:
        return ChromaVectorStore(config)
    elif store_type == 'faiss' and FAISS_AVAILABLE:
        return FAISSVectorStore(config)
    elif CHROMA_AVAILABLE:
        logger.warning(f"Requested {store_type} not available, falling back to ChromaDB")
        return ChromaVectorStore(config)
    elif FAISS_AVAILABLE:
        logger.warning(f"Requested {store_type} not available, falling back to FAISS")
        return FAISSVectorStore(config)
    else:
        raise ImportError("No vector store backend available. Install chromadb or faiss-cpu")


if __name__ == "__main__":
    # 测试向量存储
    config = {
        'type': 'chroma',
        'persist_directory': './data/test_vector_db',
        'collection_name': 'test'
    }
    
    store = create_vector_store(config)
    
    # 测试添加和检索
    test_docs = ["这是第一个测试文档", "这是第二个测试文档", "关于奖学金的说明"]
    test_embeddings = [[0.1] * 384, [0.2] * 384, [0.3] * 384]  # 模拟embedding
    
    store.add_documents(test_docs, test_embeddings)
    print(f"Document count: {store.count()}")
    
    results = store.search([0.3] * 384, top_k=2)
    for r in results:
        print(f"Score: {r.score:.4f}, Content: {r.content}")
