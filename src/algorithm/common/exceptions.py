"""项目统一异常层级。"""


class GraphRAGError(Exception):
    """所有项目异常的基类。"""


class ConfigurationError(GraphRAGError):
    """配置缺失或非法。"""


class ProviderError(GraphRAGError):
    """模型 Provider 调用失败（已归一化，不暴露厂家细节）。"""

    def __init__(self, provider: str, message: str, status_code: int | None = None, retryable: bool = False):
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        super().__init__(f"[{provider}] {message}")


class StructuredOutputError(ProviderError):
    """模型输出无法通过 response_schema 校验（重试耗尽后抛出）。

    truncated=True 表示输出被 max_tokens 截断（finish_reason=length），
    调用方可用更大预算重试。
    """

    def __init__(self, provider: str, message: str, truncated: bool = False):
        self.truncated = truncated
        super().__init__(provider, message)


class ValidationRuleError(GraphRAGError):
    """元规则校验失败。"""


class EvidenceMissingError(ValidationRuleError):
    """正式节点/关系缺少 EvidenceSpan 关联。"""
