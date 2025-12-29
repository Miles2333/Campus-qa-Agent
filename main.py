"""
校园智能答疑 Agent - 主入口
"""

import os
import sys
import argparse
import yaml
import logging

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


def load_config(config_path: str = None) -> dict:
    """加载配置"""
    if config_path is None:
        config_path = os.path.join(PROJECT_ROOT, 'config', 'config.yaml')
    
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    logger.warning(f"Config not found at {config_path}, using defaults")
    return {}


def build_knowledge_base(config: dict):
    """构建知识库"""
    from src.crawler.school_crawler import ManualDataLoader, create_sample_data
    from src.knowledge_base.document_processor import DocumentProcessor
    from src.retriever.hybrid_retriever import HybridRetriever
    
    logger.info("=" * 50)
    logger.info("开始构建知识库")
    logger.info("=" * 50)
    
    # 1. 创建示例数据（如果不存在）
    data_dir = os.path.join(PROJECT_ROOT, 'data')
    if not os.path.exists(os.path.join(data_dir, 'faq', 'faq.json')):
        logger.info("创建示例数据...")
        os.chdir(PROJECT_ROOT)
        create_sample_data()
    
    # 2. 加载数据
    logger.info("加载数据...")
    loader = ManualDataLoader(os.path.join(data_dir, 'raw'))
    
    documents = []
    # 加载JSON文件
    json_docs = loader.load_json_files()
    documents.extend(json_docs)
    logger.info(f"  - 加载 {len(json_docs)} 个JSON文档")
    
    # 加载TXT文件
    txt_docs = loader.load_txt_files()
    documents.extend(txt_docs)
    logger.info(f"  - 加载 {len(txt_docs)} 个TXT文档")
    
    # 加载FAQ
    faq_list = loader.load_faq(os.path.join(data_dir, 'faq', 'faq.json'))
    logger.info(f"  - 加载 {len(faq_list)} 个FAQ")
    
    # 3. 处理文档
    logger.info("处理文档...")
    processor = DocumentProcessor(config.get('knowledge_base', {}))
    chunks = processor.process_all(documents, faq_list)
    logger.info(f"  - 生成 {len(chunks)} 个文档块")
    
    # 4. 构建索引
    logger.info("构建索引...")
    retriever = HybridRetriever(config)
    retriever.build_index(chunks)
    
    # 5. 输出统计
    stats = retriever.get_stats()
    logger.info("=" * 50)
    logger.info("知识库构建完成！")
    logger.info(f"  - 向量索引：{stats['vector_count']} 条")
    logger.info(f"  - BM25索引：{stats['bm25_count']} 条")
    logger.info("=" * 50)


def run_cli(config: dict):
    """命令行交互模式"""
    from src.agent.qa_agent import LocalQAAgent
    
    logger.info("启动命令行交互模式")
    print("\n" + "=" * 50)
    print("🎓 校园智能答疑助手 - 命令行模式")
    print("=" * 50)
    print("输入问题进行咨询，输入 'quit' 退出\n")
    
    agent = LocalQAAgent(config)
    
    while True:
        try:
            question = input("👤 你: ").strip()
            
            if not question:
                continue
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("\n再见！👋")
                break
            
            response = agent.answer(question)
            
            print(f"\n🤖 助手: {response.answer}")
            print(f"\n   [置信度: {response.confidence:.0%}]")
            if response.sources:
                print(f"   [来源: {', '.join(response.sources[:2])}]")
            print()
            
        except KeyboardInterrupt:
            print("\n\n再见！👋")
            break
        except Exception as e:
            logger.error(f"Error: {e}")
            print(f"\n抱歉，出现了一些问题：{e}\n")


def run_web(config: dict):
    """启动Web服务"""
    from web.app import main as web_main
    
    logger.info("启动Web服务")
    web_main()


def run_test(config: dict):
    """运行测试"""
    logger.info("运行测试...")
    
    # 测试检索
    from src.retriever.hybrid_retriever import HybridRetriever
    
    retriever = HybridRetriever(config)
    stats = retriever.get_stats()
    
    print("\n=== 索引状态 ===")
    print(f"向量索引: {stats['vector_count']} 条")
    print(f"BM25索引: {stats['bm25_count']} 条")
    
    # 测试检索
    test_queries = [
        "奖学金申请需要什么材料",
        "图书馆开放时间",
        "如何选课"
    ]
    
    print("\n=== 检索测试 ===")
    for query in test_queries:
        print(f"\n查询: {query}")
        results = retriever.retrieve(query, top_k=2)
        for i, r in enumerate(results, 1):
            print(f"  {i}. [Score: {r.score:.4f}] {r.content[:80]}...")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='校园智能答疑 Agent')
    parser.add_argument('--config', type=str, help='配置文件路径')
    parser.add_argument('--build-kb', action='store_true', help='构建知识库')
    parser.add_argument('--serve', action='store_true', help='启动Web服务')
    parser.add_argument('--cli', action='store_true', help='命令行模式')
    parser.add_argument('--test', action='store_true', help='运行测试')
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 执行命令
    if args.build_kb:
        build_knowledge_base(config)
    elif args.serve:
        run_web(config)
    elif args.cli:
        run_cli(config)
    elif args.test:
        run_test(config)
    else:
        # 默认显示帮助
        parser.print_help()
        print("\n示例用法:")
        print("  python main.py --build-kb    # 构建知识库")
        print("  python main.py --cli         # 命令行模式")
        print("  python main.py --serve       # 启动Web服务")
        print("  python main.py --test        # 运行测试")


if __name__ == "__main__":
    main()
