"""
BM25 索引模块
实现基于关键词的稀疏检索
"""

import os
import json
import pickle
import jieba
from typing import List, Dict, Tuple
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    logger.warning("rank_bm25 not available")


@dataclass
class BM25Result:
    """BM25检索结果"""
    content: str
    metadata: Dict
    score: float
    doc_index: int


class BM25Index:
    """BM25索引"""
    
    def __init__(self, config: dict = None):
        if not BM25_AVAILABLE:
            raise ImportError("rank_bm25 is not installed. Run: pip install rank-bm25")
        
        self.config = config or {}
        self.persist_directory = self.config.get('persist_directory', './data/bm25_index')
        self.index_file = os.path.join(self.persist_directory, 'bm25.pkl')
        self.data_file = os.path.join(self.persist_directory, 'data.json')
        
        os.makedirs(self.persist_directory, exist_ok=True)
        
        self.bm25 = None
        self.documents = []
        self.metadatas = []
        self.tokenized_docs = []
        
        # 加载自定义词典
        self._load_custom_dict()
        
        # 尝试加载已有索引
        self._load()
    
    def _load_custom_dict(self):
        """加载自定义分词词典"""
        # 添加校园相关词汇
        campus_words = [
            "奖学金", "助学金", "选课", "退课", "学分",
            "教务处", "学工处", "图书馆", "宿舍",
            "绩点", "GPA", "成绩单", "学生证",
            "国家奖学金", "励志奖学金", "学业奖学金",
            "毕业设计", "毕业论文", "答辩",
            "四六级", "考研", "保研", "推免"
        ]
        for word in campus_words:
            jieba.add_word(word)
    
    def tokenize(self, text: str) -> List[str]:
        """中文分词"""
        # 使用jieba分词
        words = jieba.lcut(text)
        # 过滤停用词和短词
        stopwords = {'的', '了', '是', '在', '和', '有', '我', '他', '她', '它', '这', '那', '个', '也', '就', '都', '而', '及', '与', '或', '等', '但', '又', '并', '到', '从', '以', '为', '对', '于'}
        words = [w for w in words if w not in stopwords and len(w) > 1]
        return words
    
    def _load(self):
        """加载索引"""
        if os.path.exists(self.index_file) and os.path.exists(self.data_file):
            try:
                with open(self.index_file, 'rb') as f:
                    self.bm25 = pickle.load(f)
                with open(self.data_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.documents = data.get('documents', [])
                    self.metadatas = data.get('metadatas', [])
                    self.tokenized_docs = data.get('tokenized_docs', [])
                logger.info(f"Loaded BM25 index with {len(self.documents)} documents")
            except Exception as e:
                logger.error(f"Failed to load BM25 index: {e}")
    
    def _save(self):
        """保存索引"""
        try:
            with open(self.index_file, 'wb') as f:
                pickle.dump(self.bm25, f)
            with open(self.data_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'documents': self.documents,
                    'metadatas': self.metadatas,
                    'tokenized_docs': self.tokenized_docs
                }, f, ensure_ascii=False)
            logger.info("BM25 index saved")
        except Exception as e:
            logger.error(f"Failed to save BM25 index: {e}")
    
    def build_index(self, documents: List[str], metadatas: List[Dict] = None):
        """构建索引"""
        self.documents = documents
        self.metadatas = metadatas or [{}] * len(documents)
        
        # 分词
        logger.info("Tokenizing documents...")
        self.tokenized_docs = [self.tokenize(doc) for doc in documents]
        
        # 构建BM25索引
        logger.info("Building BM25 index...")
        self.bm25 = BM25Okapi(self.tokenized_docs)
        
        # 保存
        self._save()
        
        logger.info(f"BM25 index built with {len(documents)} documents")
    
    def add_documents(self, documents: List[str], metadatas: List[Dict] = None):
        """增量添加文档（需要重建索引）"""
        self.documents.extend(documents)
        self.metadatas.extend(metadatas or [{}] * len(documents))
        
        # 分词新文档
        new_tokenized = [self.tokenize(doc) for doc in documents]
        self.tokenized_docs.extend(new_tokenized)
        
        # 重建索引
        self.bm25 = BM25Okapi(self.tokenized_docs)
        
        # 保存
        self._save()
        
        logger.info(f"Added {len(documents)} documents, total: {len(self.documents)}")
    
    def search(self, query: str, top_k: int = 5) -> List[BM25Result]:
        """BM25检索"""
        if self.bm25 is None or not self.documents:
            return []
        
        # 分词查询
        tokenized_query = self.tokenize(query)
        
        if not tokenized_query:
            return []
        
        # 获取分数
        scores = self.bm25.get_scores(tokenized_query)
        
        # 排序获取Top-K
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # 只返回有相关性的结果
                results.append(BM25Result(
                    content=self.documents[idx],
                    metadata=self.metadatas[idx],
                    score=float(scores[idx]),
                    doc_index=idx
                ))
        
        return results
    
    def search_with_keywords(self, query: str, keywords: List[str], top_k: int = 5) -> List[BM25Result]:
        """带关键词增强的检索"""
        # 将关键词加入查询
        enhanced_query = query + " " + " ".join(keywords)
        return self.search(enhanced_query, top_k)
    
    def count(self) -> int:
        """获取文档数量"""
        return len(self.documents)
    
    def clear(self):
        """清空索引"""
        self.bm25 = None
        self.documents = []
        self.metadatas = []
        self.tokenized_docs = []
        
        if os.path.exists(self.index_file):
            os.remove(self.index_file)
        if os.path.exists(self.data_file):
            os.remove(self.data_file)


class KeywordExtractor:
    """关键词提取器"""
    
    def __init__(self):
        # 校园领域关键词
        self.domain_keywords = {
            '奖学金': ['奖学金', '助学金', '评选', '申请', '材料', '条件', '金额'],
            '选课': ['选课', '退课', '学分', '课程', '必修', '选修', '通识'],
            '图书馆': ['图书馆', '借书', '还书', '开放', '时间', '自习'],
            '宿舍': ['宿舍', '住宿', '入住', '退宿', '水电', '报修'],
            '考试': ['考试', '补考', '重修', '成绩', '绩点', '挂科'],
            '毕业': ['毕业', '论文', '答辩', '设计', '学位', '证书'],
            '保研': ['保研', '推免', '考研', '复试', '夏令营'],
        }
    
    def extract(self, text: str) -> Tuple[str, List[str]]:
        """提取文本类别和关键词"""
        text_lower = text.lower()
        
        matched_category = None
        matched_keywords = []
        max_match_count = 0
        
        for category, keywords in self.domain_keywords.items():
            match_count = sum(1 for kw in keywords if kw in text_lower)
            if match_count > max_match_count:
                max_match_count = match_count
                matched_category = category
                matched_keywords = [kw for kw in keywords if kw in text_lower]
        
        return matched_category, matched_keywords
    
    def get_related_keywords(self, category: str) -> List[str]:
        """获取类别相关关键词"""
        return self.domain_keywords.get(category, [])


if __name__ == "__main__":
    # 测试BM25索引
    index = BM25Index({'persist_directory': './data/test_bm25'})
    
    # 测试数据
    test_docs = [
        "国家奖学金申请需要准备成绩单、申请表等材料，申请条件包括学习成绩排名前10%。",
        "图书馆开放时间为早8点到晚10点，周末9点开门。可以借阅10本书，借期30天。",
        "选课流程：登录教务系统，进入选课模块，选择课程后提交。注意学分上限25分。",
        "宿舍入住需要携带身份证、录取通知书，到宿管中心办理入住手续。"
    ]
    
    index.build_index(test_docs)
    print(f"Index size: {index.count()}")
    
    # 测试检索
    query = "奖学金怎么申请"
    results = index.search(query, top_k=2)
    
    print(f"\nQuery: {query}")
    for r in results:
        print(f"Score: {r.score:.4f}")
        print(f"Content: {r.content[:100]}...")
        print()
