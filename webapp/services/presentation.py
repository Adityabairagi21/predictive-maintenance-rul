"""Small formatting helpers shared by templates."""


def status_class(status: str) -> str:
    return {"CRITICAL": "critical", "WARNING": "warning", "NORMAL": "normal"}.get(str(status).upper(), "neutral")


def fmt_rul(value) -> str:
    try:
        return f"{float(value):,.1f}"
    except (TypeError, ValueError):
        return "–"


SHORT_ACTIONS = {"CRITICAL": "Schedule immediately", "WARNING": "Plan maintenance soon", "NORMAL": "Continue monitoring"}


def short_action(status: str) -> str:
    return SHORT_ACTIONS.get(str(status).upper(), "")
