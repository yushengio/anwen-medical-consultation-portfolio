"""文档访问控制在存储查询前完成。"""
import json

from src.agents.context import UserContext
from src.core.auth import ROLES


def document_filter(access: UserContext | None, doc_type: str | None = None) -> str | None:
    if access is None or not access.user_id or access.role not in ROLES:
        return None
    public = '(acl_role == "public" and acl_department_id == 0)'
    if access.role == "doctor":
        department = access.department_id
        criteria = f'{public} or (acl_role == "doctor" and acl_department_id == {department})' if (
            type(department) is int and department > 0
        ) else public
    else:
        criteria = f'{public} or (acl_role == "{access.role}" and acl_department_id == 0)'
    if doc_type:
        return f"({criteria}) and doc_type == {json.dumps(doc_type, ensure_ascii=False)}"
    return f"({criteria})"
