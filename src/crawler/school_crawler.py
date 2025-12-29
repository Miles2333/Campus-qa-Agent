"""
校园数据爬取模块
支持爬取学校官网、教务处通知等信息
"""

import os
import re
import json
import time
import hashlib
import requests
from bs4 import BeautifulSoup
from datetime import datetime
from typing import List, Dict, Optional
from urllib.parse import urljoin, urlparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SchoolCrawler:
    """校园网站爬虫"""
    
    def __init__(self, config: dict):
        self.config = config
        self.session = requests.Session()
        self.session.headers.update(config.get('request', {}).get('headers', {}))
        self.timeout = config.get('request', {}).get('timeout', 10)
        self.delay = config.get('request', {}).get('delay', 1)
        self.visited_urls = set()
        self.data_dir = "./data/raw"
        os.makedirs(self.data_dir, exist_ok=True)
    
    def fetch_page(self, url: str) -> Optional[str]:
        """获取网页内容"""
        if url in self.visited_urls:
            return None
        
        try:
            response = self.session.get(url, timeout=self.timeout)
            response.encoding = response.apparent_encoding
            self.visited_urls.add(url)
            time.sleep(self.delay)  # 礼貌爬取
            return response.text
        except Exception as e:
            logger.error(f"Failed to fetch {url}: {e}")
            return None
    
    def parse_html(self, html: str, base_url: str) -> Dict:
        """解析网页内容"""
        soup = BeautifulSoup(html, 'lxml')
        
        # 移除脚本和样式
        for tag in soup(['script', 'style', 'nav', 'footer', 'header']):
            tag.decompose()
        
        # 提取标题
        title = ""
        if soup.title:
            title = soup.title.string.strip() if soup.title.string else ""
        
        # 提取正文内容
        # 尝试常见的内容容器
        content_selectors = [
            '.article-content', '.news-content', '.main-content',
            '#content', '#article', '.content', 'article',
            '.post-body', '.entry-content'
        ]
        
        content = ""
        for selector in content_selectors:
            element = soup.select_one(selector)
            if element:
                content = element.get_text(separator='\n', strip=True)
                break
        
        # 如果没找到特定容器，提取 body 内容
        if not content and soup.body:
            content = soup.body.get_text(separator='\n', strip=True)
        
        # 清理内容
        content = self._clean_text(content)
        
        # 提取链接（用于继续爬取）
        links = []
        for a in soup.find_all('a', href=True):
            href = a['href']
            full_url = urljoin(base_url, href)
            if self._is_valid_url(full_url, base_url):
                links.append(full_url)
        
        # 提取发布时间
        publish_time = self._extract_publish_time(soup, html)
        
        return {
            'title': title,
            'content': content,
            'url': base_url,
            'links': links,
            'publish_time': publish_time,
            'crawl_time': datetime.now().isoformat()
        }
    
    def _clean_text(self, text: str) -> str:
        """清理文本"""
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)
        # 移除特殊字符
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        return text.strip()
    
    def _is_valid_url(self, url: str, base_url: str) -> bool:
        """检查URL是否有效"""
        parsed_base = urlparse(base_url)
        parsed_url = urlparse(url)
        
        # 只爬取同域名下的链接
        if parsed_url.netloc != parsed_base.netloc:
            return False
        
        # 排除文件下载链接
        excluded_extensions = ['.pdf', '.doc', '.docx', '.xls', '.xlsx', '.zip', '.rar']
        if any(url.lower().endswith(ext) for ext in excluded_extensions):
            return False
        
        return True
    
    def _extract_publish_time(self, soup: BeautifulSoup, html: str) -> Optional[str]:
        """提取发布时间"""
        # 常见时间选择器
        time_selectors = [
            '.publish-time', '.post-time', '.article-time',
            '.date', '.time', '[class*="time"]', '[class*="date"]'
        ]
        
        for selector in time_selectors:
            element = soup.select_one(selector)
            if element:
                time_text = element.get_text(strip=True)
                # 尝试匹配日期格式
                date_pattern = r'\d{4}[-/年]\d{1,2}[-/月]\d{1,2}'
                match = re.search(date_pattern, time_text)
                if match:
                    return match.group()
        
        # 从正文中提取
        date_pattern = r'\d{4}[-/年]\d{1,2}[-/月]\d{1,2}'
        match = re.search(date_pattern, html[:2000])  # 只搜索前2000字符
        if match:
            return match.group()
        
        return None
    
    def crawl_site(self, base_url: str, max_pages: int = 100) -> List[Dict]:
        """爬取整个站点"""
        results = []
        to_visit = [base_url]
        
        while to_visit and len(results) < max_pages:
            url = to_visit.pop(0)
            
            if url in self.visited_urls:
                continue
            
            logger.info(f"Crawling: {url}")
            html = self.fetch_page(url)
            
            if not html:
                continue
            
            data = self.parse_html(html, url)
            
            if data['content'] and len(data['content']) > 100:
                results.append(data)
                logger.info(f"  -> Got: {data['title'][:50]}...")
            
            # 添加新链接到待爬取列表
            for link in data['links']:
                if link not in self.visited_urls and link not in to_visit:
                    to_visit.append(link)
        
        return results
    
    def save_results(self, results: List[Dict], filename: str):
        """保存爬取结果"""
        filepath = os.path.join(self.data_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved {len(results)} documents to {filepath}")
    
    def run(self, targets: List[Dict] = None) -> List[Dict]:
        """运行爬虫"""
        all_results = []
        targets = targets or self.config.get('targets', [])
        
        for target in targets:
            name = target.get('name', 'unknown')
            url = target.get('url')
            max_pages = target.get('max_pages', 100)
            
            if not url:
                continue
            
            logger.info(f"Starting crawl: {name} ({url})")
            results = self.crawl_site(url, max_pages)
            all_results.extend(results)
            
            # 按站点保存
            safe_name = re.sub(r'[^\w\u4e00-\u9fff]', '_', name)
            self.save_results(results, f"{safe_name}.json")
        
        return all_results


class ManualDataLoader:
    """手动数据加载器 - 用于加载本地文档"""
    
    def __init__(self, data_dir: str = "./data/raw"):
        self.data_dir = data_dir
    
    def load_txt_files(self, directory: str = None) -> List[Dict]:
        """加载txt文件"""
        directory = directory or self.data_dir
        results = []
        
        for filename in os.listdir(directory):
            if filename.endswith('.txt'):
                filepath = os.path.join(directory, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                results.append({
                    'title': filename.replace('.txt', ''),
                    'content': content,
                    'source': filepath,
                    'type': 'txt'
                })
        
        return results
    
    def load_json_files(self, directory: str = None) -> List[Dict]:
        """加载json文件"""
        directory = directory or self.data_dir
        results = []
        
        for filename in os.listdir(directory):
            if filename.endswith('.json'):
                filepath = os.path.join(directory, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                if isinstance(data, list):
                    results.extend(data)
                else:
                    results.append(data)
        
        return results
    
    def load_faq(self, filepath: str = "./data/faq/faq.json") -> List[Dict]:
        """加载FAQ问答对"""
        if not os.path.exists(filepath):
            return []
        
        with open(filepath, 'r', encoding='utf-8') as f:
            faq_data = json.load(f)
        
        return faq_data


# 示例FAQ数据模板
SAMPLE_FAQ = [
    {
        "question": "奖学金申请需要什么材料？",
        "answer": """奖学金申请需要准备以下材料：

1. **基本材料**
   - 奖学金申请表（学工处网站下载）
   - 学生证复印件
   - 身份证复印件

2. **成绩证明**
   - 上一学年成绩单（教务处盖章）
   - GPA证明或排名证明

3. **荣誉证书**（如有）
   - 竞赛获奖证书复印件
   - 科研成果证明
   - 社会实践证明

4. **特殊材料**（针对特定奖学金）
   - 贫困证明（国家助学金）
   - 推荐信（校长奖学金）

**申请时间**：每年9月-10月
**提交地点**：学院学工办

更多信息请查阅《学生手册》第五章或咨询辅导员。""",
        "category": "奖学金",
        "keywords": ["奖学金", "申请材料", "助学金"]
    },
    {
        "question": "如何进行选课？",
        "answer": """选课流程如下：

1. **登录教务系统**
   - 网址：jwxt.example.edu.cn
   - 账号：学号
   - 密码：初始为身份证后6位

2. **选课时间**
   - 第一轮选课：开学前两周
   - 第二轮补选：开学第一周
   - 第三轮退课：开学第二周

3. **操作步骤**
   - 进入"网上选课"模块
   - 选择课程类型（必修/选修/通识）
   - 点击"选课"按钮
   - 确认课程时间无冲突
   - 提交选课申请

4. **注意事项**
   - 每学期学分上限：25学分
   - 必修课优先级高于选修课
   - 热门课程建议第一轮抢课

如遇选课问题，请联系教务处：电话 xxxx-xxxxxxx""",
        "category": "选课",
        "keywords": ["选课", "教务系统", "学分"]
    },
    {
        "question": "图书馆开放时间是什么？",
        "answer": """图书馆开放时间：

**主馆（综合楼）**
- 周一至周五：8:00 - 22:00
- 周六、周日：9:00 - 21:00

**自习室**
- 每天：7:00 - 23:00
- 考试周延长至：7:00 - 24:00

**电子阅览室**
- 周一至周五：8:30 - 21:30
- 周末：9:00 - 20:00

**特殊说明**
- 法定节假日开放时间见图书馆公告
- 寒暑假开放时间另行通知
- 闭馆前30分钟停止入馆

**借阅规则**
- 本科生：最多借10本，借期30天
- 研究生：最多借20本，借期60天
- 续借：可续借1次，需在到期前3天办理""",
        "category": "图书馆",
        "keywords": ["图书馆", "开放时间", "借阅"]
    }
]


def create_sample_data():
    """创建示例数据"""
    os.makedirs("./data/raw", exist_ok=True)
    os.makedirs("./data/faq", exist_ok=True)
    
    # 保存示例FAQ
    with open("./data/faq/faq.json", 'w', encoding='utf-8') as f:
        json.dump(SAMPLE_FAQ, f, ensure_ascii=False, indent=2)
    
    # 创建示例通知文档
    sample_notices = [
        {
            "title": "2024年秋季学期开学通知",
            "content": """各位同学：

2024年秋季学期将于9月1日正式开学，现将有关事项通知如下：

一、报到时间
- 老生报到：8月30日-31日
- 新生报到：9月1日-2日

二、报到地点
- 老生：各学院学工办
- 新生：学校体育馆

三、报到材料
1. 学生证
2. 身份证
3. 缴费凭证

四、注意事项
- 请提前完成学费缴纳
- 宿舍入住需提前预约
- 如有特殊情况请提前请假

教务处
2024年8月20日""",
            "category": "通知公告",
            "publish_time": "2024-08-20"
        },
        {
            "title": "关于2024年国家奖学金评选的通知",
            "content": """各学院：

根据教育部《国家奖学金评审办法》，现启动2024年国家奖学金评选工作：

一、评选条件
1. 学习成绩排名前10%
2. 综合素质测评排名前10%
3. 无违纪处分记录

二、奖励标准
- 国家奖学金：8000元/人

三、申请流程
1. 学生本人申请（9月15日前）
2. 班级民主评议（9月20日前）
3. 学院审核公示（9月25日前）
4. 学校评审确定（10月10日前）

四、提交材料
1. 《国家奖学金申请审批表》
2. 成绩单原件
3. 获奖证书复印件
4. 个人事迹材料（1000字）

学生工作处
2024年9月1日""",
            "category": "奖学金",
            "publish_time": "2024-09-01"
        }
    ]
    
    with open("./data/raw/sample_notices.json", 'w', encoding='utf-8') as f:
        json.dump(sample_notices, f, ensure_ascii=False, indent=2)
    
    logger.info("Sample data created successfully!")


if __name__ == "__main__":
    # 创建示例数据
    create_sample_data()
    
    # 如果要实际爬取，取消下面的注释并配置真实URL
    # config = {
    #     'targets': [
    #         {'name': '学校官网', 'url': 'https://www.example.edu.cn', 'max_pages': 50}
    #     ],
    #     'request': {
    #         'timeout': 10,
    #         'delay': 1,
    #         'headers': {'User-Agent': 'Mozilla/5.0'}
    #     }
    # }
    # crawler = SchoolCrawler(config)
    # results = crawler.run()
