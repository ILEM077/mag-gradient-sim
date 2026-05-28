"""默认运行配置；也可通过命令行 --model 覆盖."""

from src.simulator import MODEL_CHOICES, ModelName

# 改这里即可切换默认模型："gradient" | "lorentz"
DEFAULT_MODEL: ModelName = "gradient"
