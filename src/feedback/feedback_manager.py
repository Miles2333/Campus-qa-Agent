"""
反馈管理模块
收集用户反馈、监控Badcase、生成分析报告
"""

import os
import json
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from dataclasses import dataclass, field, asdict
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Feedback:
    """用户反馈"""
    conversation_id: str
    question: str
    answer: str
    is_helpful: bool
    comment: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    category: str = ""
    tags: List[str] = field(default_factory=list)


@dataclass 
class BadCase:
    """Badcase记录"""
    feedback: Feedback
    error_type: str  # 'incorrect' / 'incomplete' / 'unclear' / 'irrelevant'
    severity: str  # 'high' / 'medium' / 'low'
    root_cause: str = ""
    solution: str = ""
    status: str = "open"  # 'open' / 'in_progress' / 'resolved'


class FeedbackManager:
    """反馈管理器"""
    
    def __init__(self, config: dict = None):
        self.config = config or {}
        self.storage_path = self.config.get('storage_path', './data/feedback')
        os.makedirs(self.storage_path, exist_ok=True)
        
        # 文件路径
        self.feedback_file = os.path.join(self.storage_path, 'feedback.json')
        self.badcase_file = os.path.join(self.storage_path, 'badcases.json')
        self.stats_file = os.path.join(self.storage_path, 'stats.json')
        
        # 加载数据
        self.feedbacks: List[Feedback] = self._load_feedbacks()
        self.badcases: List[BadCase] = self._load_badcases()
        
        # Badcase配置
        badcase_config = self.config.get('badcase', {})
        self.badcase_enabled = badcase_config.get('enabled', True)
        self.negative_threshold = badcase_config.get('threshold', 0.5)
        
        logger.info(f"FeedbackManager initialized, loaded {len(self.feedbacks)} feedbacks")
    
    def _load_feedbacks(self) -> List[Feedback]:
        """加载反馈数据"""
        if not os.path.exists(self.feedback_file):
            return []
        
        try:
            with open(self.feedback_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return [Feedback(**item) for item in data]
        except Exception as e:
            logger.error(f"Failed to load feedbacks: {e}")
            return []
    
    def _load_badcases(self) -> List[BadCase]:
        """加载Badcase数据"""
        if not os.path.exists(self.badcase_file):
            return []
        
        try:
            with open(self.badcase_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                badcases = []
                for item in data:
                    feedback_data = item.pop('feedback')
                    feedback = Feedback(**feedback_data)
                    badcases.append(BadCase(feedback=feedback, **item))
                return badcases
        except Exception as e:
            logger.error(f"Failed to load badcases: {e}")
            return []
    
    def _save_feedbacks(self):
        """保存反馈数据"""
        try:
            with open(self.feedback_file, 'w', encoding='utf-8') as f:
                data = [asdict(fb) for fb in self.feedbacks]
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save feedbacks: {e}")
    
    def _save_badcases(self):
        """保存Badcase数据"""
        try:
            with open(self.badcase_file, 'w', encoding='utf-8') as f:
                data = []
                for bc in self.badcases:
                    bc_dict = asdict(bc)
                    data.append(bc_dict)
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save badcases: {e}")
    
    def record_feedback(
        self,
        conversation_id: str,
        question: str,
        answer: str,
        is_helpful: bool,
        comment: str = ""
    ) -> Feedback:
        """记录反馈"""
        # 自动分类
        category = self._categorize_question(question)
        
        feedback = Feedback(
            conversation_id=conversation_id,
            question=question,
            answer=answer,
            is_helpful=is_helpful,
            comment=comment,
            category=category
        )
        
        self.feedbacks.append(feedback)
        self._save_feedbacks()
        
        # 检查是否需要标记为Badcase
        if not is_helpful and self.badcase_enabled:
            self._create_badcase(feedback)
        
        logger.info(f"Recorded feedback: helpful={is_helpful}, category={category}")
        return feedback
    
    def _categorize_question(self, question: str) -> str:
        """自动分类问题"""
        categories = {
            '奖学金': ['奖学金', '助学金', '评优', '评选'],
            '选课': ['选课', '退课', '学分', '课程'],
            '图书馆': ['图书馆', '借书', '还书', '自习'],
            '宿舍': ['宿舍', '住宿', '水电', '报修'],
            '考试': ['考试', '成绩', '补考', '重修'],
            '就业': ['就业', '实习', '招聘', '简历'],
            '其他': []
        }
        
        question_lower = question.lower()
        for category, keywords in categories.items():
            if any(kw in question_lower for kw in keywords):
                return category
        
        return '其他'
    
    def _create_badcase(self, feedback: Feedback):
        """创建Badcase"""
        # 分析错误类型
        error_type = self._analyze_error_type(feedback)
        severity = self._assess_severity(feedback)
        
        badcase = BadCase(
            feedback=feedback,
            error_type=error_type,
            severity=severity
        )
        
        self.badcases.append(badcase)
        self._save_badcases()
        
        logger.warning(f"New badcase: {error_type}, severity={severity}")
    
    def _analyze_error_type(self, feedback: Feedback) -> str:
        """分析错误类型"""
        comment = feedback.comment.lower()
        
        if any(kw in comment for kw in ['错误', '不对', '不正确', '错了']):
            return 'incorrect'
        elif any(kw in comment for kw in ['不完整', '缺少', '没有说']):
            return 'incomplete'
        elif any(kw in comment for kw in ['不清楚', '看不懂', '模糊']):
            return 'unclear'
        elif any(kw in comment for kw in ['无关', '答非所问', '不相关']):
            return 'irrelevant'
        
        return 'unclear'
    
    def _assess_severity(self, feedback: Feedback) -> str:
        """评估严重程度"""
        # 高频问题类别的错误更严重
        high_priority_categories = ['奖学金', '选课', '考试']
        
        if feedback.category in high_priority_categories:
            return 'high'
        elif feedback.comment and len(feedback.comment) > 50:
            return 'medium'
        
        return 'low'
    
    def get_statistics(self, days: int = 30) -> Dict:
        """获取统计数据"""
        cutoff = datetime.now() - timedelta(days=days)
        recent_feedbacks = [
            fb for fb in self.feedbacks
            if datetime.fromisoformat(fb.timestamp) > cutoff
        ]
        
        if not recent_feedbacks:
            return {'total': 0, 'helpful_rate': 0}
        
        total = len(recent_feedbacks)
        helpful = sum(1 for fb in recent_feedbacks if fb.is_helpful)
        helpful_rate = helpful / total if total > 0 else 0
        
        # 按类别统计
        category_stats = defaultdict(lambda: {'total': 0, 'helpful': 0})
        for fb in recent_feedbacks:
            category_stats[fb.category]['total'] += 1
            if fb.is_helpful:
                category_stats[fb.category]['helpful'] += 1
        
        # 计算各类别满意率
        for cat in category_stats:
            stats = category_stats[cat]
            stats['rate'] = stats['helpful'] / stats['total'] if stats['total'] > 0 else 0
        
        return {
            'total': total,
            'helpful': helpful,
            'helpful_rate': helpful_rate,
            'category_stats': dict(category_stats),
            'badcase_count': len([bc for bc in self.badcases if bc.status == 'open']),
            'period_days': days
        }
    
    def get_badcase_report(self) -> Dict:
        """生成Badcase报告"""
        open_badcases = [bc for bc in self.badcases if bc.status == 'open']
        
        # 按错误类型分组
        by_error_type = defaultdict(list)
        for bc in open_badcases:
            by_error_type[bc.error_type].append(bc)
        
        # 按严重程度分组
        by_severity = defaultdict(list)
        for bc in open_badcases:
            by_severity[bc.severity].append(bc)
        
        # 按类别分组
        by_category = defaultdict(list)
        for bc in open_badcases:
            by_category[bc.feedback.category].append(bc)
        
        return {
            'total_open': len(open_badcases),
            'by_error_type': {k: len(v) for k, v in by_error_type.items()},
            'by_severity': {k: len(v) for k, v in by_severity.items()},
            'by_category': {k: len(v) for k, v in by_category.items()},
            'top_issues': self._get_top_issues(open_badcases)
        }
    
    def _get_top_issues(self, badcases: List[BadCase], top_n: int = 5) -> List[Dict]:
        """获取Top问题"""
        # 按问题相似度聚类（简化版：按关键词）
        issue_groups = defaultdict(list)
        
        for bc in badcases:
            # 简单用类别+错误类型分组
            key = f"{bc.feedback.category}_{bc.error_type}"
            issue_groups[key].append(bc)
        
        # 排序
        sorted_groups = sorted(
            issue_groups.items(),
            key=lambda x: len(x[1]),
            reverse=True
        )[:top_n]
        
        return [
            {
                'issue': key,
                'count': len(cases),
                'example_question': cases[0].feedback.question,
                'severity': cases[0].severity
            }
            for key, cases in sorted_groups
        ]
    
    def resolve_badcase(self, badcase_index: int, solution: str, root_cause: str = ""):
        """解决Badcase"""
        if 0 <= badcase_index < len(self.badcases):
            self.badcases[badcase_index].status = 'resolved'
            self.badcases[badcase_index].solution = solution
            self.badcases[badcase_index].root_cause = root_cause
            self._save_badcases()
            logger.info(f"Resolved badcase {badcase_index}")
    
    def export_for_training(self, output_path: str = None) -> str:
        """导出数据用于训练优化"""
        output_path = output_path or os.path.join(self.storage_path, 'training_data.json')
        
        # 筛选有价值的数据
        training_data = []
        
        # 1. 正向反馈作为正例
        for fb in self.feedbacks:
            if fb.is_helpful:
                training_data.append({
                    'type': 'positive',
                    'question': fb.question,
                    'answer': fb.answer,
                    'category': fb.category
                })
        
        # 2. Badcase作为需要改进的案例
        for bc in self.badcases:
            training_data.append({
                'type': 'negative',
                'question': bc.feedback.question,
                'answer': bc.feedback.answer,
                'category': bc.feedback.category,
                'error_type': bc.error_type,
                'comment': bc.feedback.comment,
                'solution': bc.solution
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(training_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Exported {len(training_data)} records to {output_path}")
        return output_path


class AnalyticsDashboard:
    """分析仪表盘"""
    
    def __init__(self, feedback_manager: FeedbackManager):
        self.fm = feedback_manager
    
    def generate_daily_report(self) -> str:
        """生成每日报告"""
        stats = self.fm.get_statistics(days=1)
        badcase_report = self.fm.get_badcase_report()
        
        report = f"""
# 📊 校园智能答疑 - 每日报告
生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}

## 概览
- 今日问答量：{stats['total']}
- 用户满意率：{stats['helpful_rate']:.1%}
- 待处理Badcase：{badcase_report['total_open']}

## 类别分布
"""
        for cat, cat_stats in stats.get('category_stats', {}).items():
            report += f"- {cat}：{cat_stats['total']} 条，满意率 {cat_stats['rate']:.1%}\n"
        
        report += """
## Badcase分析
"""
        if badcase_report['top_issues']:
            for issue in badcase_report['top_issues']:
                report += f"- [{issue['severity']}] {issue['issue']}：{issue['count']} 个\n"
                report += f"  示例：{issue['example_question'][:50]}...\n"
        else:
            report += "- 暂无待处理的Badcase\n"
        
        return report
    
    def generate_weekly_report(self) -> str:
        """生成周报"""
        stats = self.fm.get_statistics(days=7)
        
        report = f"""
# 📊 校园智能答疑 - 周报
报告周期：过去7天
生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}

## 核心指标
| 指标 | 数值 |
|------|------|
| 总问答量 | {stats['total']} |
| 用户满意率 | {stats['helpful_rate']:.1%} |
| 待处理Badcase | {stats['badcase_count']} |

## 类别表现
| 类别 | 问答量 | 满意率 |
|------|--------|--------|
"""
        for cat, cat_stats in stats.get('category_stats', {}).items():
            report += f"| {cat} | {cat_stats['total']} | {cat_stats['rate']:.1%} |\n"
        
        return report


if __name__ == "__main__":
    # 测试反馈系统
    fm = FeedbackManager({'storage_path': './data/test_feedback'})
    
    # 模拟反馈
    fm.record_feedback(
        conversation_id="test_001",
        question="奖学金申请需要什么材料？",
        answer="需要申请表、成绩单等...",
        is_helpful=True
    )
    
    fm.record_feedback(
        conversation_id="test_002",
        question="选课怎么选？",
        answer="登录教务系统...",
        is_helpful=False,
        comment="回答不完整，缺少具体步骤"
    )
    
    # 打印统计
    print("\n=== 统计数据 ===")
    stats = fm.get_statistics(days=30)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    
    # 打印Badcase报告
    print("\n=== Badcase报告 ===")
    report = fm.get_badcase_report()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    
    # 生成日报
    dashboard = AnalyticsDashboard(fm)
    print("\n=== 每日报告 ===")
    print(dashboard.generate_daily_report())
