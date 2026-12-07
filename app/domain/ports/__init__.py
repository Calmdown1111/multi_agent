# Domain Ports（依赖倒置接口）
#
# 设计理念（生产级设计 的 ports/adapters）：
# - Domain 层（本目录）只定义"接口长什么样"，不关心实现
# - Infrastructure 层实现这些接口（Qdrant / OpenAI / HTTP）
# - Application 层（UseCase）依赖接口，不依赖具体实现
#
# 好处：
# 1. 可替换：今天用 Qdrant，明天换 PG 向量库，只改 Infrastructure
# 2. 可测试：单元测试时用 Mock 实现，不用真的调外部 API
# 3. 可演进：Domain 稳定，Infrastructure 随便改
