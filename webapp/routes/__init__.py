from functools import wraps

from flask import abort
from flask_login import current_user, login_required


def admin_required(view):
    """Server-side role check: non-admins get 403 even if they type the URL directly."""
    @wraps(view)
    @login_required
    def wrapped(*args, **kwargs):
        if not current_user.is_admin:
            abort(403)
        return view(*args, **kwargs)
    return wrapped
