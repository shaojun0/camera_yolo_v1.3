from trigger.trigger_base import BaseTriggerStrategy
from trigger.strategies import NoBeltStrategy, PipeBurstStrategy, OxygenTankFallenStrategy, NoHelmetStrategy
from trigger.oxygen3d import OxygenTank3DStrategy

_REGISTRY: dict[str, type[BaseTriggerStrategy]] = {
    "no_belt": NoBeltStrategy,
    "pipe_burst": PipeBurstStrategy,
    "oxygen_tank_fallen": OxygenTankFallenStrategy,
    "oxygen_tank_fallen_3d": OxygenTank3DStrategy,
    "no_helmet": NoHelmetStrategy,
}

def create_strategy(name: str, **kwargs) -> BaseTriggerStrategy:
    cls = _REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"未知策略: {name}，可选: {list(_REGISTRY)}")
    return cls(**kwargs)

def register_strategy(name: str, cls: type[BaseTriggerStrategy]) -> None:
    """运行时注册新策略"""
    _REGISTRY[name] = cls