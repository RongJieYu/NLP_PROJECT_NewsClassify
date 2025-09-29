import torch.nn as nn
from transformers import BertModel
from transformers import BertTokenizer
import torch
# 导入PyTorch的Dataset基类，所有自定义数据集都需要继承此类
from torch.utils.data import Dataset, DataLoader
from torch import optim
import os


class bertClassifier(nn.Module):
    def __init__(self, model_path, class_num) -> None:
        """
        微调模型，让模型按新闻分类任务输出结果
        :param model_path:
        :param class_num: 分类的类别数
        """
        super().__init__()
        # 调用与训练模型
        self.bert = BertModel.from_pretrained(model_path)
        # 用于分类 class_num为任务类别数
        self.classifier_layer = nn.Linear(self.bert.config.hidden_size, class_num)

    def forward(self, input_ids, attention_mask):
        features = self.bert(input_ids, attention_mask)
        logits = self.classifier_layer(features.pooler_output)
        return logits


class TextClassifyDataset(Dataset):
    """
    构造数据集，把所有数据分成文本 和 标签 元组
    """

    def __init__(self, file_path):
        self.examples = list()
        file = open(file_path, 'r', encoding='utf-8')
        for line in file:
            # 数据集中文本 和 标签 以\t分割
            text, label = line.strip().split('\t')
            self.examples.append((text, int(label)))
        file.close()

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def collate_fn(batch, tokenizer):
    """
    用于dataloader，对于每个小批量的数据进行分词和填充
    :param batch:数据
    :param tokenizer:分词器
    :return:返回分词后的向量 bert可以处理的；遮罩向量；数据分类正确标签
    """
    # batch->examples:[(text,label)....]
    texts = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    labels = torch.tensor(labels, dtype=torch.long)
    # tokens是个字典
    tokens = tokenizer(text=texts, add_special_tokens=True, padding=True, truncation=True, return_tensors='pt',
                       max_length=128)
    return tokens['input_ids'], tokens['attention_mask'], labels


# ---------------------------------------训练器部分，使用train
def Trainer():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('在{}上训练'.format(device))

    model_path = './google-bert-chinese'
    trainData_path = './data_set/Chinese_Text_MultiClassification_Dataset/train.txt'
    # 加载bert分词器
    tokenizer = BertTokenizer.from_pretrained(model_path)
    # 实例化数据集对象
    dataset = TextClassifyDataset(trainData_path)

    """
    torch.utils.data.Dataset 是一个抽象类，它定义了一种所有数据集都应遵守的协议。这个协议的核心是两个必须实现的方法：__len__(self) 和 __getitem__(self, index)。
    __len__ 方法告诉 DataLoader 数据集的总大小。__getitem__ 方法告诉 DataLoader 如何根据索引（index）获取单个数据样本。

    dataset :你将 dataset 对象直接传递给 DataLoader 时，数据并不会一次性全部加载到内存中。
             DataLoader 在需要构建一个批次（batch）时，会根据批次大小（batch_size）生成一系列索引，
             然后调用 dataset 对象的 __getitem__ 方法，一次只获取一个样本，直到凑齐一个批次的数据。
    shuffle :打乱数据
    collate_fn :从dataset中获取的样本列表（一个批次的文本和标签）打包成一个batch。
                这个函数会调用tokenizer将文本转换为模型所需的张量格式（如input_ids等）
    """
    # dataloader 包含batch分组处理后的数据
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True, collate_fn=lambda x: collate_fn(x, tokenizer))
    # 实例化模型
    model = bertClassifier(model_path, class_num=10).to(device)

    """
    将模型设置为训练模式。
    因为神经网络中的某些层在训练和评估（或称推理、预测） 时的行为应该是不同的。如果不进行切换，可能会导致训练不稳定或评估结果不准确。
    train模式:开启dropout,batchnorm
    eval评估模式:关闭dropout,batchnorm
    """
    model.train()

    # 里使用的是AdamW，它是Adam优化器的一个变体，常用于Transformer模型
    optimizer = optim.AdamW(model.parameters(), lr=5e-5)
    # 交叉熵损失误差
    criterion = nn.CrossEntropyLoss().to(device)
    # 模型保存目录
    os.makedirs('output_models', exist_ok=True)
    epochs = 10
    for epoch in range(1, epochs + 1):
        # 获取每个batch数据
        for batch_idx, data in enumerate(dataloader):
            # 节约时间 只训练前500个批次
            if batch_idx >= 500:
                break

            input_ids = data[0].to(device)
            attention_mask = data[1].to(device)
            labels = data[2].to(device)

            # 训练前都要梯度清零
            optimizer.zero_grad()
            output = model(input_ids, attention_mask)

            # CrossEntropyLoss会根据 labels 中提供的正确类别索引，去 LogSoftmax 的输出中找到对应的概率值
            # 所以labels只要存放正确标签的索引即可，无需转换成和output同样维度的向量
            loss = criterion(output, labels)
            # 梯度下降
            loss.backward()
            # 参数更新
            optimizer.step()
            # 输出概率最高的索引位置
            predict = torch.argmax(output, dim=-1)

            """
            计算当前批数正确输出数
            不加 .item() 返回的是一个只包含一个元素的 PyTorch 张量（Tensor）。 tensor(110, device='cuda:0')
            加了 .item() 返回的是一个标准的 Python 数字（int 或 float）。    110
            这个 .item() 方法只能对只包含一个元素的张量使用。它的作用是，从这个张量中提取出那个唯一的数值
            """
            correct_num = (predict == labels).sum().item()
            # 计算当前批次准确率
            acc = correct_num / len(output)

            print('epoch:{}/{}  batch:{}/{}  loss:{}  acc:{}'.format(epoch, epochs, batch_idx, len(dataloader),
                                                                     loss.item(), acc))
        # 模型保存命名
        model_name = f'./output_models/news_classify{epoch}.pth'
        print('save_model:{}'.format(model_name))
        # 保存模型 model.state_dict() 保存权重参数
        torch.save(model.state_dict(), model_name)


# ---------------------------------------评估器部分，使用test
def Evaluation():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('在{}上测试'.format(device))
    # bert模型路径
    model_path = './google-bert-chinese'
    # 实例化模型
    model = bertClassifier(model_path, 10).to(device)
    # bert的分词器
    tokenizer = BertTokenizer.from_pretrained(model_path)

    # 测试数据存放路径
    evalData_path = './data_set/Chinese_Text_MultiClassification_Dataset/test.txt'
    # 实例化数据集对象 分成(text,label)列表
    dataset = TextClassifyDataset(evalData_path)
    # 数据加载器
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True, collate_fn=lambda x: collate_fn(x, tokenizer))

    # 微调过的训练过的模型路径
    preTrainModel_path = './output_models/news_classify10.pth' #经过训练输出的模型，不训练是没有的
    # 加载状态
    preTrain_state = torch.load(preTrainModel_path)
    # 模型加载状态 也就是加载之前训练好的模型参数
    model.load_state_dict(preTrain_state)

    # 存放每个批次的准确率
    all_acc_list = []

    # 设置模型为评估状态
    model.eval()
    with torch.no_grad():
        for batch_id, data in enumerate(dataloader):
            input_ids = data[0].to(device)
            attention_mask = data[1].to(device)
            labels = data[2].to(device)

            output = model(input_ids, attention_mask)
            # 输出模型预测概率最大标签
            predict = torch.argmax(output, dim=-1)
            # 计算正确率
            correct_num = (predict == labels).sum().item()
            acc = correct_num / len(output)
            all_acc_list.append(acc)

            print(f'batch:{batch_id + 1}/{len(dataloader)}  '
                  f'correct_num:{correct_num}/{len(output)}  '
                  f'acc:{acc:.4f}')
        print(f'模型在测试集上综合准确率为:{sum(all_acc_list) / len(all_acc_list) : 0.4f}')


# --------------------------- user输入新闻，让模型预测
def Tester(news, class_list, device, model_path, tokenizer, preTrainModel_path):
    class_num = len(class_list)
    model = bertClassifier(model_path, class_num).to(device)
    preTrain_state = torch.load(preTrainModel_path)
    model.load_state_dict(preTrain_state)
    model.eval()

    # 分词器
    tokens = tokenizer(text=news, add_special_tokens=True, padding=True, truncation=True, return_tensors='pt',
                       max_length=128)
    input_ids = tokens['input_ids'].to(device)
    attention_mask = tokens['attention_mask'].to(device)
    output = model(input_ids, attention_mask)
    predict = torch.argmax(output, dim=-1)
    for id in range(len(news)):
        print(f'新闻标题：{news[id]}     类别：{class_list[predict[id]]}')


class_list = ['金融', '房产', '经济', '教育', '科技', '社会', '国际', '体育', '游戏', '娱乐']
class_num = len(class_list)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# bert模型路径
model_path = './google-bert-chinese'
# bert的分词器
tokenizer = BertTokenizer.from_pretrained(model_path)
# 微调过的训练过的模型路径
preTrainModel_path = './output_models/news_classify10.pth' #经过训练输出的模型，不训练是没有的
Tester(
    ['首例脑机接口设备人体移植完成', '我要早点发论文，早点达到毕业条件', '学校规定：学生每个学期至少要有25次的运动记录',
     'steam上的只狼游玩体验差'], class_list, device, model_path, tokenizer, preTrainModel_path)

# --------------------------------------
if __name__ == '__main__':
    print()
