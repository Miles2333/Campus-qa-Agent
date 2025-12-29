"""
文档处理模块
负责文档分块、清洗和预处理
"""

import re
import hashlib
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Document:
    """文档数据类"""
    content: str
    metadata: Dict = field(default_factory=dict)
    doc_id: str = ""
    
    def __post_init__(self):
        if not self.doc_id:
            self.doc_id = hashlib.md5(self.content.encode()).hexdigest()[:12]


@dataclass
class Chunk:
    """文档块数据类"""
    content: str
    metadata: Dict = field(default_factory=dict)
    chunk_id: str = ""
    doc_id: str = ""
    chunk_type: str = "content"  # content / summary / faq
    
    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = hashlib.md5(
                f"{self.doc_id}_{self.content[:50]}".encode()
            ).hexdigest()[:12]


class DocumentProcessor:
    """文档处理器"""
    
    def __init__(self, config: dict = None):
        self.config = config or {}
        chunk_config = self.config.get('chunk', {})
        self.chunk_size = chunk_config.get('size', 500)
        self.chunk_overlap = chunk_config.get('overlap', 50)
        self.separators = chunk_config.get('separators', ["\n\n", "\n", "。", "；", " "])
    
    def clean_text(self, text: str) -> str:
        """清理文本"""
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)
        # 移除特殊字符
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        # 移除HTML标签残留
        text = re.sub(r'<[^>]+>', '', text)
        # 统一标点符号
        text = text.replace('，', ',').replace('：', ':').replace('；', ';')
        return text.strip()
    
    def split_text(self, text: str, separators: List[str] = None) -> List[str]:
        """递归分割文本"""
        separators = separators or self.separators
        
        if not separators:
            # 没有分隔符了，直接按长度切分
            return self._split_by_length(text)
        
        separator = separators[0]
        remaining_separators = separators[1:]
        
        # 按当前分隔符切分
        splits = text.split(separator)
        
        result = []
        current_chunk = ""
        
        for split in splits:
            # 如果当前块加上新内容不超过限制
            test_chunk = current_chunk + separator + split if current_chunk else split
            
            if len(test_chunk) <= self.chunk_size:
                current_chunk = test_chunk
            else:
                # 当前块已满
                if current_chunk:
                    # 如果当前块太大，继续递归分割
                    if len(current_chunk) > self.chunk_size:
                        result.extend(self.split_text(current_chunk, remaining_separators))
                    else:
                        result.append(current_chunk)
                
                # 开始新块
                if len(split) > self.chunk_size:
                    # 新内容本身就超过限制，递归分割
                    result.extend(self.split_text(split, remaining_separators))
                    current_chunk = ""
                else:
                    current_chunk = split
        
        # 处理最后一块
        if current_chunk:
            if len(current_chunk) > self.chunk_size:
                result.extend(self.split_text(current_chunk, remaining_separators))
            else:
                result.append(current_chunk)
        
        return result
    
    def _split_by_length(self, text: str) -> List[str]:
        """按固定长度切分（带重叠）"""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - self.chunk_overlap
        
        return chunks
    
    def process_document(self, doc: Dict) -> Tuple[Document, List[Chunk]]:
        """处理单个文档"""
        content = doc.get('content', '')
        title = doc.get('title', '')
        
        # 清理文本
        content = self.clean_text(content)
        
        # 创建文档对象
        metadata = {
            'title': title,
            'source': doc.get('url') or doc.get('source', ''),
            'category': doc.get('category', ''),
            'publish_time': doc.get('publish_time', ''),
        }
        document = Document(content=content, metadata=metadata)
        
        # 分块处理
        chunks = []
        
        # 1. 添加标题+摘要块（用于快速匹配）
        summary = self._generate_summary(title, content)
        if summary:
            chunks.append(Chunk(
                content=summary,
                metadata={**metadata, 'chunk_index': 0},
                doc_id=document.doc_id,
                chunk_type='summary'
            ))
        
        # 2. 添加内容块
        text_chunks = self.split_text(content)
        for i, chunk_text in enumerate(text_chunks):
            if chunk_text.strip():
                chunks.append(Chunk(
                    content=chunk_text.strip(),
                    metadata={**metadata, 'chunk_index': i + 1},
                    doc_id=document.doc_id,
                    chunk_type='content'
                ))
        
        return document, chunks
    
    def _generate_summary(self, title: str, content: str, max_length: int = 200) -> str:
        """生成摘要"""
        # 简单摘要：标题 + 前N个字符
        summary = f"【{title}】" if title else ""
        
        # 提取前几句话作为摘要
        sentences = re.split(r'[。！？\n]', content)
        current_length = len(summary)
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if current_length + len(sentence) > max_length:
                break
            summary += sentence + "。"
            current_length += len(sentence) + 1
        
        return summary
    
    def process_faq(self, faq_list: List[Dict]) -> List[Chunk]:
        """处理FAQ数据"""
        chunks = []
        
        for faq in faq_list:
            question = faq.get('question', '')
            answer = faq.get('answer', '')
            category = faq.get('category', '')
            keywords = faq.get('keywords', [])
            
            # FAQ作为一个整体块
            faq_content = f"问题：{question}\n\n回答：{answer}"
            
            metadata = {
                'title': question,
                'category': category,
                'keywords': keywords,
                'source': 'FAQ',
                'question': question,
                'answer': answer
            }
            
            chunks.append(Chunk(
                content=faq_content,
                metadata=metadata,
                chunk_type='faq'
            ))
        
        return chunks
    
    def process_all(self, documents: List[Dict], faq_list: List[Dict] = None) -> List[Chunk]:
        """处理所有文档"""
        all_chunks = []
        
        # 处理普通文档
        for doc in documents:
            try:
                document, chunks = self.process_document(doc)
                all_chunks.extend(chunks)
                logger.info(f"Processed: {doc.get('title', 'Unknown')[:30]}... -> {len(chunks)} chunks")
            except Exception as e:
                logger.error(f"Failed to process document: {e}")
        
        # 处理FAQ
        if faq_list:
            faq_chunks = self.process_faq(faq_list)
            all_chunks.extend(faq_chunks)
            logger.info(f"Processed {len(faq_chunks)} FAQ entries")
        
        logger.info(f"Total chunks: {len(all_chunks)}")
        return all_chunks


class ChunkAnalyzer:
    """分块分析器 - 用于质量检查"""
    
    @staticmethod
    def analyze_chunks(chunks: List[Chunk]) -> Dict:
        """分析分块质量"""
        if not chunks:
            return {}
        
        lengths = [len(c.content) for c in chunks]
        types = {}
        for c in chunks:
            types[c.chunk_type] = types.get(c.chunk_type, 0) + 1
        
        return {
            'total_chunks': len(chunks),
            'avg_length': sum(lengths) / len(lengths),
            'min_length': min(lengths),
            'max_length': max(lengths),
            'chunk_types': types
        }
    
    @staticmethod
    def find_duplicates(chunks: List[Chunk], threshold: float = 0.9) -> List[Tuple[int, int]]:
        """查找重复块"""
        duplicates = []
        
        for i in range(len(chunks)):
            for j in range(i + 1, len(chunks)):
                similarity = ChunkAnalyzer._calculate_similarity(
                    chunks[i].content, chunks[j].content
                )
                if similarity > threshold:
                    duplicates.append((i, j))
        
        return duplicates
    
    @staticmethod
    def _calculate_similarity(text1: str, text2: str) -> float:
        """计算文本相似度（简单Jaccard）"""
        set1 = set(text1)
        set2 = set(text2)
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union if union > 0 else 0


if __name__ == "__main__":
    # 测试文档处理
    processor = DocumentProcessor({
        'chunk': {
            'size': 500,
            'overlap': 50
        }
    })
    
    # 测试文档
    test_doc = {
        'title': '测试文档',
        'content': '这是一个测试文档的内容。' * 100,
        'url': 'http://example.com/test'
    }
    
    document, chunks = processor.process_document(test_doc)
    print(f"Document ID: {document.doc_id}")
    print(f"Chunks: {len(chunks)}")
    
    for i, chunk in enumerate(chunks[:3]):
        print(f"\nChunk {i}: [{chunk.chunk_type}]")
        print(f"  Content: {chunk.content[:100]}...")
