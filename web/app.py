"""
Web 交互界面
基于 Gradio 实现聊天界面
"""

import os
import sys
import uuid
import json
from datetime import datetime

# 添加项目根目录
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import gradio as gr
import yaml

from src.agent.qa_agent import QAAgent, LocalQAAgent
from src.feedback.feedback_manager import FeedbackManager


# 全局变量
agent = None
feedback_manager = None


def load_config():
    """加载配置"""
    config_path = os.path.join(os.path.dirname(__file__), '../config/config.yaml')
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    return {}


def init_agent(use_local: bool = False):
    """初始化Agent"""
    global agent, feedback_manager
    
    config = load_config()
    
    if use_local:
        agent = LocalQAAgent(config)
    else:
        agent = QAAgent(config)
    
    feedback_manager = FeedbackManager(config.get('feedback', {}))
    
    return agent


def chat(message: str, history: list, conversation_id: str):
    """聊天回调函数"""
    global agent
    
    if agent is None:
        init_agent(use_local=False)
    
    # 检查是否请求人工服务
    if message.strip().lower() in ['人工', '转人工', '人工服务']:
        return "正在为您转接人工客服，请稍候...\n\n📞 您也可以直接拨打服务热线：xxx-xxxxxxx"
    
    # 获取Agent回答
    response = agent.answer(message, conversation_id)
    
    # 构建回复
    reply = response.answer
    
    # 添加元信息
    meta_info = []
    if response.confidence < 0.8:
        meta_info.append(f"⚠️ 置信度：{response.confidence:.0%}")
    if response.sources:
        meta_info.append(f"📎 来源：{', '.join(response.sources[:2])}")
    
    if meta_info:
        reply += "\n\n---\n" + " | ".join(meta_info)
    
    return reply


def submit_feedback(
    conversation_id: str,
    question: str,
    answer: str,
    is_helpful: bool,
    comment: str
):
    """提交反馈"""
    global feedback_manager
    
    if feedback_manager is None:
        return "反馈系统未初始化"
    
    feedback_manager.record_feedback(
        conversation_id=conversation_id,
        question=question,
        answer=answer,
        is_helpful=is_helpful,
        comment=comment
    )
    
    return "感谢您的反馈！我们会持续优化服务。" if is_helpful else "感谢您的反馈！我们会尽快改进。"


def create_demo():
    """创建Gradio界面"""
    
    # 生成会话ID
    def get_conversation_id():
        return str(uuid.uuid4())[:8]
    
    with gr.Blocks(
        title="校园智能答疑助手",
        theme=gr.themes.Soft(),
        css="""
        .feedback-btn { margin: 5px; }
        .header { text-align: center; margin-bottom: 20px; }
        """
    ) as demo:
        
        # 会话ID（隐藏）
        conversation_id = gr.State(get_conversation_id)
        
        # 标题
        gr.Markdown("""
        # 🎓 校园智能答疑助手
        
        我是您的校园服务小助手，可以回答关于**选课、奖学金、图书馆、宿舍**等问题。
        
        如需人工服务，请输入"人工"。
        """)
        
        # 聊天界面
        chatbot = gr.Chatbot(
            label="对话",
            height=450,
            show_label=False,
            avatar_images=(None, "https://api.dicebear.com/7.x/bottts/svg?seed=campus")
        )
        
        with gr.Row():
            msg = gr.Textbox(
                label="输入问题",
                placeholder="请输入您的问题，如：奖学金申请需要什么材料？",
                scale=4,
                show_label=False
            )
            submit_btn = gr.Button("发送", variant="primary", scale=1)
        
        # 快捷问题
        gr.Markdown("### 💡 常见问题")
        with gr.Row():
            gr.Button("奖学金申请材料").click(
                lambda: "奖学金申请需要什么材料？",
                outputs=msg
            )
            gr.Button("选课流程").click(
                lambda: "选课流程是什么？",
                outputs=msg
            )
            gr.Button("图书馆开放时间").click(
                lambda: "图书馆开放时间是什么？",
                outputs=msg
            )
            gr.Button("宿舍报修").click(
                lambda: "宿舍怎么报修？",
                outputs=msg
            )
        
        # 反馈区域
        with gr.Accordion("📝 反馈", open=False):
            gr.Markdown("您的反馈将帮助我们改进服务")
            with gr.Row():
                helpful_btn = gr.Button("👍 有帮助", elem_classes="feedback-btn")
                not_helpful_btn = gr.Button("👎 需改进", elem_classes="feedback-btn")
            
            feedback_comment = gr.Textbox(
                label="补充说明（可选）",
                placeholder="请描述问题或建议...",
                lines=2
            )
            feedback_submit = gr.Button("提交反馈")
            feedback_result = gr.Markdown("")
        
        # 存储最后的问答（用于反馈）
        last_qa = gr.State({"question": "", "answer": ""})
        
        # 聊天逻辑
        def respond(message, chat_history, conv_id):
            if not message.strip():
                return "", chat_history, {"question": "", "answer": ""}
            
            bot_response = chat(message, chat_history, conv_id)
            chat_history.append((message, bot_response))
            
            return "", chat_history, {"question": message, "answer": bot_response}
        
        # 绑定事件
        msg.submit(
            respond,
            [msg, chatbot, conversation_id],
            [msg, chatbot, last_qa]
        )
        submit_btn.click(
            respond,
            [msg, chatbot, conversation_id],
            [msg, chatbot, last_qa]
        )
        
        # 反馈逻辑
        def handle_feedback(conv_id, qa, is_helpful, comment):
            if not qa.get("question"):
                return "请先进行对话后再提交反馈"
            
            return submit_feedback(
                conv_id,
                qa["question"],
                qa["answer"],
                is_helpful,
                comment
            )
        
        helpful_btn.click(
            lambda conv_id, qa, comment: handle_feedback(conv_id, qa, True, comment),
            [conversation_id, last_qa, feedback_comment],
            feedback_result
        )
        
        not_helpful_btn.click(
            lambda conv_id, qa, comment: handle_feedback(conv_id, qa, False, comment),
            [conversation_id, last_qa, feedback_comment],
            feedback_result
        )
        
        # 页脚
        gr.Markdown("""
        ---
        💬 **提示**：
        - 问题越具体，回答越准确
        - 如信息有出入，以学校官网为准
        - 紧急问题请直接联系相关部门
        """)
    
    return demo


def main():
    """主函数"""
    # 初始化Agent（使用DeepSeek API）
    init_agent(use_local=False)
    
    # 创建界面
    demo = create_demo()
    
    # 启动服务
    config = load_config()
    web_config = config.get('web', {})
    
    demo.launch(
        server_name=web_config.get('host', '0.0.0.0'),
        server_port=web_config.get('port', 7860),
        share=web_config.get('share', False),
        show_api=False
    )


if __name__ == "__main__":
    main()
