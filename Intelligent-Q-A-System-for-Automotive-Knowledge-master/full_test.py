# -*- coding: utf-8 -*-
"""
完整系统测试脚本
"""

import requests
import json
import sys
import io

# 修复编码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def test_rag_system():
    """测试RAG系统"""
    base_url = "http://127.0.0.1:5000"

    test_cases = [
        ("领克03的安全气囊在哪里", "安全气囊位置"),
        ("如何调节驾驶员座椅", "座椅调节"),
        ("车辆有哪些驾驶模式", "驾驶模式"),
        ("如何使用自适应巡航", "ACC巡航"),
        ("如何更换轮胎", "轮胎更换"),
        ("领克汽车有什么特点", "领克特点"),
    ]

    print("=" * 70)
    print("智能汽车问答系统测试")
    print("=" * 70)

    for query, category in test_cases:
        print(f"\n{'='*70}")
        print(f"测试问题: {query}")
        print(f"类别: {category}")
        print("-" * 70)

        try:
            response = requests.post(
                f"{base_url}/send_message",
                json={"user_input": query},
                timeout=180
            )
            result = response.json()
            response_text = result.get('response', '')

            # 只打印前300个字符
            print(f"回复长度: {len(response_text)} 字符")
            print(f"回复内容预览:")
            print(response_text[:500] if len(response_text) > 500 else response_text)
        except Exception as e:
            print(f"请求失败: {e}")

    print("\n" + "=" * 70)
    print("测试完成!")
    print("=" * 70)


if __name__ == "__main__":
    test_rag_system()
