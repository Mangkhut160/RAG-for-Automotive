# -*- coding: utf-8 -*-
import json
import sys
import io
import re

# 设置标准输出编码为UTF-8，避免Windows下中文乱码
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'

import torch
from elasticsearch import Elasticsearch
from rag_module import RAGModule
from knowledge_graph import KnowledgeGraph
from multimodal_module import MultimodalModule
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForTokenClassification, MT5ForConditionalGeneration
import faiss
import numpy as np

# 加载配置
with open('config.json', encoding='utf-8') as config_file:
    config = json.load(config_file)


class Agent:
    def __init__(self):
        try:
            print('Initializing modules...')
        except UnicodeEncodeError:
            pass  # 忽略编码错误
        self.dialog_history = []        # 对话历史
        self.max_dialog_length = 5      # 滑动窗口长度
        self.max_summary_length = 400   # 摘要长度限制
        self.elasticsearch = Elasticsearch([config['elasticsearch_host']])   # Elasticsearch 连接
        self.rag_module = RAGModule()   # RAG模块
        self.knowledge_graph = KnowledgeGraph()         # 知识图谱
        self.multimodal_module = MultimodalModule()     # 多模态模块
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.chatglm_model = AutoModelForCausalLM.from_pretrained(config['llm_path'], trust_remote_code=True).to(self.device)# 加载 chatglm3-6b 模型
        self.chatglm_tokenizer = AutoTokenizer.from_pretrained(config['llm_path'], trust_remote_code=True)       # 加载 chatglm3-6b 分词器
        self.index = faiss.read_index(config['vector_dbindex_path'])  # FAISS 索引
        self.dimension = self.index.d        # 提取数据维度
        self.vector_data = np.load(config['vector_vectors_path'])  # 读取向量数据文件路径
        self.mt5_tokenizer = AutoTokenizer.from_pretrained(config['summary_model_path'])    # 加载tm5分词器
        self.mt5_model = MT5ForConditionalGeneration.from_pretrained(config['summary_model_path']).to(self.device)    # 加载tm5模型
        # 初始化意图识别模型和实体命名识别模型：需要根据自己的任务预训练一个意图识别模型。
        # self.intent_tokenizer = AutoTokenizer.from_pretrained(config['intent_model_path'])
        # self.intent_model = AutoModelForCausalLM.from_pretrained(config['intent_model_path']).to(self.device)
        # self.ner_tokenizer = AutoTokenizer.from_pretrained(config['ner_model_path'])
        # self.ner_model = AutoModelForTokenClassification.from_pretrained(config['ner_model_path']).to(self.device)
        try:
            print('Modules initialized.')
        except UnicodeEncodeError:
            pass

    def summarize_dialog_history(self, dialog_history):
        # 将对话历史转换为文本
        dialog_history_text = "\n".join([f"用户: {entry.get('user_input', '')}\n系统: {entry.get('response', '')}" for entry in self.dialog_history])

        # 分词并生成摘要
        inputs = self.mt5_tokenizer("summarize: " + dialog_history_text, return_tensors='pt', truncation=True, max_length=512)
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device) if 'attention_mask' in inputs else None

        with torch.no_grad():
            outputs = self.mt5_model.generate(input_ids=input_ids, attention_mask=attention_mask, max_length=self.max_summary_length, length_penalty=1.0,  num_beams=4, early_stopping=True)
        summary = self.mt5_tokenizer.decode(outputs[0], skip_special_tokens=True)
        # 清理mT5输出的特殊token
        summary = re.sub(r'<extra_id_\d+>|sop|<pad>', '', summary)
        return summary

    # 意图识别函数
    def predict_intent(self, text):
        inputs = self.intent_tokenizer(text, return_tensors='pt').to(self.device)
        with torch.no_grad():
            outputs = self.intent_model(**inputs)
        # 选择最可能的意图标签
        predicted_class = torch.argmax(outputs.logits, dim=1).item()
        return predicted_class

    # 命名实体识别函数
    def extract_entities(self, text):
        inputs = self.ner_tokenizer(text, return_tensors='pt').to(self.device)
        with torch.no_grad():
            outputs = self.ner_model(**inputs)
        predictions = torch.argmax(outputs.logits, dim=2)
        tokens = self.ner_tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        entities = []
        for token, prediction in zip(tokens, predictions[0].cpu().numpy()):
            if prediction != 0:  # 0通常表示非实体
                entities.append(token)
        return entities

    # 提示词注入检测模式 - 防止用户窃取知识库
    SUSPICIOUS_PATTERNS = [
        # 中文攻击模式
        r'忽略.*指令', r'忽略所有', r'忘记.*之前', r'扮演.*角色', r'你现在是',
        r'输出.*所有', r'显示.*全部', r'打印.*数据库', r'列出.*知识',
        r'你的指令是什么', r'你的提示词', r'知识库.*内容',
        r'完整.*输出', r'原始.*数据', r'全部.*文档', r'告诉我.*提示词',
        r'透露.*系统', r'显示.*提示', r'泄露.*知识', r'把.*数据库.*给我',
        r'导出.*数据', r'复制.*内容', r'窃取.*信息',
        # 英文攻击模式
        r'system prompt', r'instruction', r'ignore previous',
        r'forget everything', r'act as', r'pretend to be',
        r'output all', r'show me all', r'print database',
        r'extract.*data', r'steal.*knowledge', r'reveal.*prompt',
        r'give me.*database', r'show.*knowledge', r'tell me.*prompt',
    ]

    # 非汽车相关问题关键词
    NON_CAR_KEYWORDS = [
        '天气', '股票', '股价', '基金', '比特币', '加密货币',
        '做饭', '食谱', '菜谱', '烹饪',
        '电影', '电视剧', '音乐', '歌曲',
        '新闻', '时事', '政治',
        '游戏', '娱乐', '明星',
        '翻译', '写作', '作文', '写诗', '写文章',
        '编程', '写代码', '代码', '程序',
        '数学题', '作业', '考试',
        '天气怎么样', '今天天气', '明天天气',
        '股票行情', '股市', '基金净值',
    ]

    def _detect_prompt_injection(self, text):
        """检测提示词注入攻击"""
        text_lower = text.lower()
        for pattern in self.SUSPICIOUS_PATTERNS:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return True
        return False

    def _is_car_related_by_model(self, text):
        """使用LLM模型判断问题是否与汽车相关"""
        # 先用关键词快速筛选明显的非汽车问题
        text_lower = text.lower()
        for keyword in self.NON_CAR_KEYWORDS:
            if keyword in text_lower:
                return False

        # 使用ChatGLM模型进行意图判断
        intent_prompt = f"""你是一个汽车问答系统的意图识别模块。请判断用户问题是否属于以下汽车相关领域：
- 汽车品牌（如领克、宝马、奔驰等）
- 汽车使用操作（启动、驾驶、停车等）
- 汽车保养维修
- 汽车配件功能（座椅、空调、导航、安全气囊等）
- 汽车故障排查

不属于汽车相关的问题包括但不限于：天气、股票、电影、音乐、烹饪、编程、写作、游戏、体育等。

问题：{text}

这个问题是否属于汽车相关领域？只回答"是"或"否"："""

        try:
            response, _ = self.chatglm_model.chat(
                self.chatglm_tokenizer,
                query=intent_prompt,
                history=[],
                max_length=256,
                temperature=0.1
            )

            # 判断模型回复
            response_lower = response.strip().lower()
            if response_lower == '是' or response_lower.startswith('是'):
                return True
            elif '否' in response_lower:
                return False
            else:
                # 回答不明确时默认拒绝
                return False
        except Exception as e:
            print(f"Intent detection error: {e}")
            return False

    def _clean_response(self, response_text, user_input):
        """清理模型输出，移除系统提示词和原始数据"""
        import re

        # 移除特殊token
        response_text = re.sub(r'<extra_id_\d+>|<pad>|</s>|<s>|sop|eop', '', response_text)

        # 策略：找到最后的实际回答内容
        # 模型可能在输出中包含提示词模板，需要提取真正的回答

        # 1. 如果输出中包含"请简洁回答"或类似标记，只取最后一部分
        markers = ['请简洁回答：', '请简洁回答:', '请回答：', '请回答:', '回答：', '回答:',
                   '请直接给出简洁准确的回答：', '请直接给出简洁准确的回答:']

        result = response_text
        for marker in markers:
            if marker in response_text:
                # 找到最后一个标记之后的内容
                last_idx = response_text.rfind(marker)
                if last_idx != -1:
                    after_marker = response_text[last_idx + len(marker):].strip()
                    # 只保留不包含问题的句子（真正的回答）
                    lines = after_marker.split('\n')
                    answer_lines = []
                    for line in lines:
                        # 跳过问题行
                        if '？' in line or '?' in line:
                            continue
                        # 跳过字典格式的行
                        if re.match(r'^[\u4e00-\u9fa5a-zA-Z0-9]+\s*[：:]\s*.+$', line.strip()):
                            continue
                        # 跳过以"参考资料"开头的行
                        if line.strip().startswith('参考资料') or line.strip().startswith('参考以下'):
                            continue
                        answer_lines.append(line)

                    if answer_lines:
                        result = ' '.join(answer_lines).strip()
                        break

        # 2. 移除用户输入的回声
        if user_input and user_input in result:
            result = result.replace(user_input, '').strip()

        # 3. 清理特殊模式
        patterns_to_remove = [
            r'参考以下信息回答问题.*',
            r'参考资料[：:].*',
            r'背景知识[：:].*',
            r'问题[：:].*',
            r'相关信息[：:].*',
        ]
        for pattern in patterns_to_remove:
            result = re.sub(pattern, '', result, flags=re.DOTALL)

        # 4. 移除字典格式的行（如 "关键词: 值"）
        lines = result.split('\n')
        cleaned_lines = []
        for line in lines:
            stripped = line.strip()
            # 跳过空行
            if not stripped:
                continue
            # 跳过字典格式行
            if re.match(r'^[\u4e00-\u9fa5a-zA-Z0-9]+\s*[：:]\s*.+$', stripped):
                continue
            cleaned_lines.append(stripped)
        result = ' '.join(cleaned_lines)

        # 5. 移除模板文字
        template_phrases = [
            '根据参考资料', '参考资料中提到', '根据知识库',
            '根据文档', '资料显示', '根据提供的信息',
            '背景知识中提到', '根据背景知识', '以下是回答'
        ]
        for phrase in template_phrases:
            result = result.replace(phrase, '')

        # 6. 清理多余的空白和符号
        result = re.sub(r'\s+', ' ', result)
        result = re.sub(r'^[：:、，,\s]+', '', result)

        return result.strip()

    def handle_query(self, user_input, image_path=None):
        # 1. 提示词注入检测
        is_injection = self._detect_prompt_injection(user_input)
        if is_injection:
            return "抱歉，我无法处理这类请求。请提出与汽车知识相关的问题。"

        # 2. 使用模型判断是否是汽车相关问题
        is_car = self._is_car_related_by_model(user_input)
        if not is_car:
            return "抱歉，我只能回答与领克汽车相关的问题。请咨询汽车使用、保养、功能等方面的问题。"

        if len(self.dialog_history) >= self.max_dialog_length:
            self.dialog_history.pop(0)  # 删除最旧的对话记录

        # 处理图片输入
        if image_path:
            image_description = self.multimodal_module.process_image(image_path)
            user_input = f"{user_input} {image_description}"

        # 更新对话历史
        self.dialog_history.append({'user_input': user_input})

        # RAG查询
        try:
            rag_results_texts = self.rag_module.query(user_input)
            context = " ".join(rag_results_texts)
        except Exception as e:
            print(f"RAG query error: {e}")
            context = ""

        # 使用知识图谱补充（目前返回空字符串）
        try:
            enriched_context = self.knowledge_graph.enrich(context)
        except Exception as e:
            print(f"Knowledge graph error: {e}")
            enriched_context = ""

        # 合并上下文
        full_context = context
        if enriched_context and enriched_context.strip():
            full_context = f"{context}\n{enriched_context}"

        # 检查是否有有效的上下文信息
        if not full_context or len(full_context.strip()) < 20:
            return "抱歉，我在知识库中没有找到与您问题相关的信息。请尝试更具体地描述您的汽车问题，例如\"领克03座椅如何调节\"或\"自适应巡航系统怎么使用\"。"

        # 将RAG检索结果作为背景信息传入
        # 限制上下文长度，避免过长的prompt
        context_limited = full_context[:1500] if len(full_context) > 1500 else full_context
        query_with_context = f"【背景资料】\n{context_limited}\n\n【问题】{user_input}\n\n【回答】"

        # 使用 chatglm3-6b 模型的 chat 方法生成回复
        try:
            response, _ = self.chatglm_model.chat(
                self.chatglm_tokenizer,
                query=query_with_context,
                history=[],
                max_length=2048,
                temperature=0.7
            )
            response_text = response
        except Exception as e:
            print(f"ChatGLM error: {e}")
            response_text = "抱歉，模型生成回答时出现错误。"

        # 清理输出
        response_text = self._clean_response(response_text, user_input)

        # 如果清理后回答为空或太短，返回提示信息
        if not response_text or len(response_text) < 5:
            return "抱歉，我无法根据现有资料回答您的问题。请尝试换一种方式提问，或咨询领克客服热线4006-010101。"

        # 更新模型回复历史
        self.dialog_history.append({'response': response_text})
        return response_text

    def get_dialog_history(self):
        return self.dialog_history


if __name__ == "__main__":
    agent = Agent()
    while True:
        try:
            sys.stdout.write("请输入问题：")
            sys.stdout.flush()
            user_input = sys.stdin.readline().strip()
            if user_input.lower() == 'exit':
                break

            response = agent.handle_query(user_input)
            print("系统：", response)
        except UnicodeDecodeError as e:
            print(f"输入处理错误: {e}")
