import torch
from transformers import BertTokenizer, BertModel
import torch.nn.functional as F

# 加载模型和分词器（复用你的MatSciBERT）
model_name = "m3rg-iitd/matscibert"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name)
model.eval()  # 推理模式，关闭dropout

# 语料文件路径
corpus_path = "/data01/cuikaixi/MatSciBERT-main/MatSciBERT-main/train_corpus.txt"

# ================= 核心修改1————line改成sentence ==================
# 1. 读取所有干净行
with open(corpus_path, "r", encoding="utf-8") as f:
    all_lines = [line.strip() for line in f if line.strip()]

# 2. 知识库只存问题
knowledge_base = [{"question": line} for line in all_lines]

# 3. 函数：输入一句话，返回【真正的下一个完整句子】（按 . ? ! 断句）
def get_next_sentence(target_sentence):
    try:
        idx = all_lines.index(target_sentence)
        collected = []
        # 从下一行开始收集，直到找到完整句子
        for i in range(idx + 1, len(all_lines)):
            part = all_lines[i]
            collected.append(part)
            # 遇到句号/问号/感叹号 → 这一句结束
            if part.endswith((".", "?", "!")):
                break
        return " ".join(collected).strip()
    except:
        return ""

# ==============================================================

# 预处理知识库：将所有问题转换成嵌入向量
def get_text_embedding(text):
    """将文本转换成句子级嵌入向量"""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )
    with torch.no_grad():
        outputs = model(**inputs)
    # 取<CLS> token的输出作为句子嵌入（BERT的常规做法）
    embedding = outputs.last_hidden_state[:, 0, :]
    # 归一化向量（提升相似度计算稳定性）
    embedding = F.normalize(embedding, p=2, dim=1)
    return embedding

# 预计算知识库中所有问题的嵌入
kb_embeddings = [get_text_embedding(item["question"]) for item in knowledge_base]

# 终端交互式问答
print("===== MatSciBERT 简易问答系统 =====")
print("输入 'exit' 退出程序")
print("示例问题：What is the structure of SiO2?\n")

while True:
    # 获取用户输入
    user_question = input("请输入你的问题：").strip()
    if user_question.lower() == "exit":
        print("程序退出！")
        break
    if not user_question:
        print("请输入有效问题！\n")
        continue
    
    # 计算用户问题的嵌入
    user_embedding = get_text_embedding(user_question)
    
    # 计算与知识库中所有问题的相似度
    similarities = []
    for kb_emb in kb_embeddings:
        # 余弦相似度 = 向量点积（因为已归一化）
        sim = torch.matmul(user_embedding, kb_emb.T).item()
        similarities.append(sim)
    
    # 找到相似度最高的问题
    max_sim_idx = torch.argmax(torch.tensor(similarities)).item()
    max_sim = similarities[max_sim_idx]
    
    # =============== 【核心修改2————拼接答案 开始】 ===============
    best_sentence = knowledge_base[max_sim_idx]["question"]
    next_sentence = get_next_sentence(best_sentence)
    final_answer = best_sentence + " " + next_sentence
    # ===================== 【核心修改2 结束】 =====================

    # 输出结果================= 【修改3】 ==================
    print(f"\n匹配到最相似的问题（相似度：{max_sim:.4f}）：")
    print(f"Q: {best_sentence}")
    print(f"A: {final_answer}\n")