import json

# 加载问题数据
with open('data/questions.json', 'r', encoding='utf-8') as f:
    questions = json.load(f)

# 汽车领域关键词
car_keywords = [
    "领克", "宝马", "奔驰", "奥迪", "特斯拉", "比亚迪", "大众", "丰田", "本田",
    "Model", "SUV", "轿车", "轮胎", "发动机", "安全气囊", "安全带", "座椅",
    "方向盘", "车窗", "雨刮", "大灯", "尾灯", "后视镜", "天窗", "车门", "尾门",
    "空调", "ACC", "泊车", "导航", "HUD", "巡航", "充电", "动力电池", "胎压",
    "防盗", "蓝牙", "行车记录仪", "驾驶", "启动", "熄火", "加油", "换挡",
    "制动", "转向", "油耗", "保养", "维修", "故障", "警告灯", "仪表盘",
    "车辆", "汽车", "车", "座椅通风", "儿童", "遥控", "钥匙", "混合动力",
    "电动汽车", "挡风玻璃", "雾灯", "氛围灯", "阅读灯", "电源", "USB",
    "无线充电", "OTA", "拖车", "保险丝", "机油", "冷却液", "洗涤液"
]

def detect_intent(text, keywords):
    matched = []
    for kw in keywords:
        if kw in text:
            matched.append(kw)
    return "car_question" if matched else "other", matched

# 统计
car_count = 0
other_count = 0
other_samples = []

for q in questions:
    text = q['question']
    intent, matched = detect_intent(text, car_keywords)
    if intent == "car_question":
        car_count += 1
    else:
        other_count += 1
        if len(other_samples) < 10:
            other_samples.append(text)

print(f"总问题数: {len(questions)}")
print(f"识别为汽车问题: {car_count} ({car_count/len(questions)*100:.1f}%)")
print(f"识别为非汽车问题: {other_count} ({other_count/len(questions)*100:.1f}%)")
print(f"\n被识别为非汽车问题的样本:")
for i, s in enumerate(other_samples, 1):
    print(f"{i}. {s}")

# 生成自动标注文件
results = []
for q in questions:
    text = q['question']
    intent, matched = detect_intent(text, car_keywords)
    results.append({
        "text": text,
        "intent": intent,
        "matched_keywords": matched
    })

with open('data/auto_labeled_intent.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\n自动标注结果已保存到 data/auto_labeled_intent.json")
