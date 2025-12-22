import re
import json
from swift.plugin import ORM, orms

class CitationRewardFunction(ORM):

    def format_check(self, completion):
        # 定义合法的 statement 块的模式
        pattern = r'<statement>.*?<cite>.*?</cite></statement>'
        
        # 找出所有匹配的块
        matches = re.findall(pattern, completion, re.DOTALL)
        
        # 将所有匹配的块拼接起来
        reconstructed = '\n\n'.join(matches)
        
        # 如果拼接结果等于原字符串
        if reconstructed == completion:
            return True
        return False

    def normalize(self, data):
        # 获取最小值和最大值
        min_value = min(data)
        max_value = max(data)
        
        # 防止最大值和最小值相等导致除零错误
        if max_value == min_value:
            return [0] * len(data)  # 所有值都相同，直接返回0列表

        # 归一化
        normalized_data = [(x - min_value) / (max_value - min_value) for x in data]
        return normalized_data

    def __call__(self, completions, **kwargs):
        rewards = []
        for completion in completions:
            print("=======================================")
            try:
                total_reward = 0.0
                completion = json.loads(completion)
                if self.format_check(completion["generated_text"]):
                    format_reward = 0.01
                    total_reward += format_reward
                    print(f"通过格式检查: 赋予奖励{format_reward}")
                    
                    # 引用奖励
                    adjusted_values_list = []
                    for stmt in completion["stmt_attn"]:
                        chunk_attn = self.normalize([stmt["chunk_attn"][key] for key in stmt["chunk_attn"]])
                        citations = stmt["citations"]
                        mean_value = sum(chunk_attn)/len(chunk_attn)
                        adjusted_values = []
                        for index in citations:
                            # 获取对应索引的归一化值
                            value = chunk_attn[index]
                            # 减去平均值
                            adjusted_value = value - mean_value
                            adjusted_values.append(adjusted_value)
                        length = len(adjusted_values) if len(adjusted_values) > 0 else 1
                        adjusted_values_list.append(sum(adjusted_values) / length)
                        print(f'生成Statement: {stmt["stmt_text"]}')
                        print(f'模型生成Cite: {stmt["citations"]}')
                        print(f'引用Reward: {sum(adjusted_values) / length}')
                    length = len(adjusted_values_list) if len(adjusted_values_list) > 0 else 1
                    final_citation_reward = sum(adjusted_values_list) / length
                    total_reward += final_citation_reward
                    print(f"通过引用奖励计算: 赋予奖励{final_citation_reward}")
                else:
                    print("未通过格式检查: 不给予奖励")
                rewards.append(total_reward)
            except Exception as e:
                print(f"奖励计算失败: {e}")
                rewards.append(0.0)
            print("=======================================")
        return rewards

orms['citation']= CitationRewardFunction

if __name__ == "__main__":
    def format_reward(completion):
        # 定义合法的 statement 块的模式
        pattern = r'<statement>.*?<cite>.*?</cite></statement>'
        
        # 找出所有匹配的块
        matches = re.findall(pattern, completion, re.DOTALL)
        
        # 将所有匹配的块拼接起来
        reconstructed = '\n\n'.join(matches)
        
        # 如果拼接结果等于原字符串（去除首尾空白后），说明中间没有其他内容
        if reconstructed == completion:
            return 1.0
        else:
            return 0.0
    
    input_ = """<statement>根据操作指南，广东省会计人员继续教育的要求如下：<cite></cite></statement>\n\n<statement>1. 会计人员应完成不少于90学分的继续教育学习，其中公需科目学分不少于30学分，专业科目学分不少于60学分。<cite>[0-0]</cite></statement>"""

    print(format_reward(input_))