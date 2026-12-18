"""报告按可信账号隔离；仅保存提取文本和核对结果，默认一天后过期。"""
import json
from datetime import datetime, timezone
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Path, UploadFile
from loguru import logger

from src.agents.inquiry.messages import EMERGENCY_MESSAGE
from src.agents.inquiry.rules import find_emergency_keyword
from src.agents.reports.analysis import analyze_pages
from src.agents.reports.parsing import parse_report
from src.core.auth import Principal
from src.core.config import get_settings
from src.core.deps import get_current_user
from src.core.llm import get_chat_model
from src.infra.redis_cache import get_redis_client

router = APIRouter(prefix="/api/v1/reports",tags=["reports"])
ReportId = Annotated[str,Path(pattern=r"^[a-f0-9]{32}$")]


def report_key(user_id: str,report_id: str):
    return f"reports:v1:{user_id}:{report_id}"


@router.post("")
async def upload_report(file: UploadFile=File(...),symptoms: str=Form("",max_length=2000),
                        user: Principal=Depends(get_current_user),redis=Depends(get_redis_client)):
    try:
        if find_emergency_keyword(symptoms):
            return {"status":"emergency","message":EMERGENCY_MESSAGE}
        filename=(file.filename or "report").replace(chr(92),"/").rsplit("/",1)[-1]
        if len(filename.encode()) > 256:
            raise HTTPException(422,"文件名过长")
        data=await file.read(get_settings().REPORT_MAX_BYTES+1)
        pages=await parse_report(filename,data)
        result=await analyze_pages(pages,get_chat_model("strong"))
        report_id=uuid4().hex
        result.update(report_id=report_id,filename=filename,status="completed",
                      created_at=datetime.now(timezone.utc).isoformat())
        await redis.set(report_key(user.user_id,report_id),json.dumps(result,ensure_ascii=False),
                        ex=get_settings().REPORT_TTL_SECONDS)
        return result
    except HTTPException:
        raise
    except ValueError as error:
        # 解析器仅产生固定中文提示；模型的校验异常不向客户端展开。
        allowed = {"报告为空或超过大小限制","文本须为UTF-8编码","文本过长或含无效字符","PDF格式损坏",
                   "仅支持文本和带文本层的PDF；扫描件及图片暂无已验证的OCR能力",
                   "PDF损坏、加密或超过解析限制","未检测到文本层；扫描件及图片暂无已验证的OCR能力",
                   "报告解析内存超限"}
        message=str(error) if str(error) in allowed else "报告信息无法完整核对，请检查原文格式"
        raise HTTPException(422,message) from None
    except TimeoutError:
        raise HTTPException(504,"报告处理超时，请缩小文件后重试") from None
    except Exception as error:
        logger.warning("报告核验失败 | type={}",type(error).__name__)
        raise HTTPException(503,"报告暂时无法核验，请稍后重试") from None
    finally:
        await file.close()


@router.get("")
async def list_reports(user: Principal=Depends(get_current_user),redis=Depends(get_redis_client)):
    result=[]
    async for key in redis.scan_iter(match=report_key(user.user_id,"*"),count=100):
        raw=await redis.get(key)
        if raw:
            item=json.loads(raw)
            result.append({field:item[field] for field in ["report_id","filename","created_at"]})
    return {"reports":sorted(result,key=lambda item:item["created_at"],reverse=True)}


@router.get("/{report_id}")
async def get_report(report_id: ReportId,user: Principal=Depends(get_current_user),redis=Depends(get_redis_client)):
    raw=await redis.get(report_key(user.user_id,report_id))
    if not raw:
        raise HTTPException(404,"报告不存在或已过期")
    return json.loads(raw)


@router.delete("/{report_id}")
async def delete_report(report_id: ReportId,user: Principal=Depends(get_current_user),redis=Depends(get_redis_client)):
    if not await redis.delete(report_key(user.user_id,report_id)):
        raise HTTPException(404,"报告不存在或已过期")
    return {"message":"报告及提取文本已删除"}
