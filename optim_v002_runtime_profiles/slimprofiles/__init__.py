"""Runtime profile planner for SlimServe."""

__all__ = ["RuntimeProfile", "load_profiles", "plan"]


def __getattr__(name):
    if name in __all__:
        from . import planner

        return getattr(planner, name)
    raise AttributeError(name)
