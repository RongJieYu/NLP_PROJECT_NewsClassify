# BertTokenizer是用于将文本转换为 BERT模型可以理解的token ID的工具。
from transformers import BertTokenizer
# BertModel是BERT模型的本体，它接受token ID作为输入并输出相应的嵌入（embeddings）
from transformers import BertModel

# bert模型所在路径
model_path = './google-bert-chinese'

# 使用BertTokenizer.from_pretrained()方法从model_path指定的路径加载预训练的BERT分词器。
# 这将加载词汇表并初始化分词器，使其能够对中文文本进行分词。
tokenizer = BertTokenizer.from_pretrained(model_path)

# 分词器最大能接受的文本长度 512
print('分词器最大能接收的文本长度:{}'.format(tokenizer.model_max_length))

texts = ['你好，世界', '我喜欢编程', '我是一个学生']
# 计算分词结果 也就是数据预处理
"""
add_special_tokens: 这个参数指示分词器在每个序列的开头和结尾添加特殊的分隔符 token。
                    对于BERT模型，这通常意味着添加 [CLS] (Classification) token 在序列开头，
                    以及 [SEP] (Separator) token 在序列结尾。这些 token 对于BERT的预训练任务和下游任务至关重要。
padding: 使输入序列达到相同的长度
truncation: 这个参数表示对序列进行截断。如果任何一个序列的长度超过了 max_length 参数
            （或者模型的最大支持长度，如果 max_length 未指定），那么它将被截断到指定的最大长度。
return_tensors: 参数指定了返回结果的张量类型。'pt' 表示返回 PyTorch 张量
max_length: 代表序列的最大长度，超过就会被截断
"""
tokens = tokenizer(text=texts, add_special_tokens=True, padding=True, truncation=True, return_tensors='pt',
                   max_length=128)
input_ids = tokens['input_ids']
attention_mask = tokens['attention_mask']
print('input_ids_shape:{}'.format(input_ids.shape))
print(input_ids)
print('attention_mask_shape:{}'.format(attention_mask.shape))
print(attention_mask)
print('----------------------------------------------------------------')
# 生成模型
model = BertModel.from_pretrained(model_path)
# 模型前向传播
# 返回值features是一个包含多个属性的对象（如last_hidden_state、pooler_output），代表模型的原始输出
features = model(input_ids, attention_mask)
# pooler_output 通常是 [CLS] token（序列的第一个 token）经过一个额外的线性层和 tanh 激活函数后的表示。
#               它被设计用于下游任务（如文本分类）的句子级别表示。 这个输出代表了整个输入序列的聚合语义信息。
pooler_output = features.pooler_output
print('pooler_output_shape:{}'.format(pooler_output.shape))
print(pooler_output)
