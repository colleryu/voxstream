import os
from openai import OpenAI
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 建议通过环境变量传入 Key，避免硬编码
client = OpenAI(
    api_key=os.environ.get("LLM_API_KEY"),
    # 如果使用兼容 OpenAI 格式的第三方服务，可在这里指定 base_url
    base_url=os.environ.get("LLM_BASE_URL"),
)

response = client.chat.completions.create(
    model=os.environ.get("LLM_MODEL"),
    messages=[
        {"role": "user", "content": "用一句话解释什么是量子纠缠。"}
    ],
    temperature=0.7,               # 可选，控制随机性
    max_tokens=256,                # 可选，限制输出长度
)

print(response.choices[0].message.content)