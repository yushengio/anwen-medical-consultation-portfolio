"""启动隔离数据库的真实API+Gradio；创建stop文件后清理本次资源。"""
import argparse
import asyncio
import hashlib
import json
import os
import secrets
import sys
from pathlib import Path
from uuid import uuid4

import asyncpg
import httpx
from pymilvus import MilvusClient
from redis.asyncio import Redis

from src.agents.knowledge.document_registry import registry_key
from src.core.config import get_settings
from src.utils.password_utils import hash_password


def serve_api(port: int, audit_path: str):
    """仅隔离验收进程记录合成问题生成的计划，不用于业务服务。"""
    import uvicorn

    from src.agents.knowledge import nl2sql
    original=nl2sql._validate_sql
    def audited(sql,**kwargs):
        result=original(sql,**kwargs)
        with Path(audit_path).open("a",encoding="utf-8") as file:
            file.write(json.dumps({"sql":sql,"valid":result[0]},ensure_ascii=False)+"\n")
        return result
    nl2sql._validate_sql=audited
    uvicorn.run("src.main:app",host="127.0.0.1",port=port)


async def run(directory: Path, api_port: int, ui_port: int):
    directory.mkdir(parents=True,exist_ok=False)
    settings=get_settings()
    run_id="ext08_"+uuid4().hex
    account_ids=[1000000000000+secrets.randbelow(1000000000000) for _ in range(4)]
    roles=["patient","doctor","operation","pharmacist"]
    env={**os.environ,"DB_NAME":run_id,"AUTH_JWT_SECRET":secrets.token_urlsafe(48),
         "KNOWLEDGE_COLLECTION":"knowledge_docs_hybrid_"+run_id,"MEMORY_COLLECTION":"memory_"+run_id,
         "DEMO_API_URL":f"http://127.0.0.1:{api_port}","LOG_LEVEL":"WARNING"}
    names=["knowledge_docs_hybrid_"+run_id,"memory_"+run_id]
    if settings.EMBEDDING_PROVIDER == "local":
        names=[name+"_local_bge_small_zh_v1_5" for name in names]
    admin=await asyncpg.connect(host=settings.DB_HOST,port=settings.DB_PORT,user=settings.DB_USER,
                               password=settings.DB_PASSWORD,database="postgres")
    await admin.execute(f'CREATE DATABASE "{run_id}"')
    processes=[]
    logs=[]
    doc=directory/(run_id+".txt")
    doc.write_text(f"合成软件验收资料 {run_id}：演示中心开放时间为工作日9点至17点。",encoding="utf-8")
    report=directory/"synthetic-report.txt"
    report.write_text("SYNTHETIC ENGINEERING REPORT\nWBC 12.0 10^9/L 3.5-9.5 H\nHb 120 g/L 115-150",encoding="utf-8")
    metadata={"run_id":run_id,"account_ids":account_ids,"api_port":api_port,"ui_port":ui_port,
              "collections":names,"document":str(doc.resolve()),"report":str(report.resolve()),"cleanup":{}}
    metadata_path=directory/"run.json"
    metadata_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    try:
        for command in [("upgrade","head"),("check",)]:
            child=await asyncio.create_subprocess_exec(sys.executable,"-m","alembic",*command,env=env,
                stdout=asyncio.subprocess.DEVNULL,stderr=asyncio.subprocess.DEVNULL)
            await child.wait()
            if child.returncode:
                raise RuntimeError("隔离库迁移失败")
        db=await asyncpg.connect(host=settings.DB_HOST,port=settings.DB_PORT,user=settings.DB_USER,
                                password=settings.DB_PASSWORD,database=run_id)
        try:
            await db.execute("INSERT INTO departments(id,name) VALUES(7,'内科'),(8,'外科')")
            await db.execute("INSERT INTO patients(id,name,gender,age) VALUES($1,'合成验收患者','男',30)",account_ids[0])
            for identity,role in zip(account_ids,roles,strict=True):
                await db.execute("INSERT INTO accounts(id,username,password_hash,role,patient_id,department_id) VALUES($1,$2,$3,$4,$5,$6)",
                    identity,"ext08_"+role,await asyncio.to_thread(hash_password,"Ext08-Test-Only-2026!"),role,
                    account_ids[0] if role=="patient" else None,7 if role=="doctor" else None)
            await db.execute("INSERT INTO consultations(patient_id,department_id,urgency_level,status,created_at) VALUES($1,7,'normal','completed',date_trunc('month',CURRENT_DATE)-interval '3 days'),($1,8,'normal','completed',date_trunc('month',CURRENT_DATE)-interval '8 days')",account_ids[0])
        finally:
            await db.close()
        api_log=(directory/"api.log").open("w",encoding="utf-8")
        ui_log=(directory/"ui.log").open("w",encoding="utf-8")
        logs=[api_log,ui_log]
        api_code=f"from scripts.run_demo_acceptance import serve_api; serve_api({api_port},{str((directory/'plans.ndjson').resolve())!r})"
        processes.append(await asyncio.create_subprocess_exec(sys.executable,"-c",api_code,
            env=env,stdout=api_log,stderr=api_log))
        ui_code=("from demos.gradio_rag import build_demo; build_demo().launch(server_name='127.0.0.1',"
                 f"server_port={ui_port},share=False,max_file_size='1mb')")
        processes.append(await asyncio.create_subprocess_exec(sys.executable,"-c",ui_code,env=env,stdout=ui_log,stderr=ui_log))
        async with httpx.AsyncClient(timeout=2) as client:
            for port in [api_port,ui_port]:
                for _ in range(60):
                    try:
                        response=await client.get(f"http://127.0.0.1:{port}/"+("openapi.json" if port==api_port else ""))
                        if response.status_code==200:
                            break
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(1)
                else:
                    raise RuntimeError("隔离验收服务启动失败")
        print(json.dumps({"ready":True,"directory":str(directory),"ui":f"http://127.0.0.1:{ui_port}"}),flush=True)
        while not (directory/"stop").exists():
            await asyncio.sleep(1)
    finally:
        for process in processes:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(),10)
                except TimeoutError:
                    process.kill()
                    await process.wait()
        for log in logs:
            log.close()
        milvus=await asyncio.to_thread(MilvusClient,uri=f"http://{settings.MILVUS_HOST}:{settings.MILVUS_PORT}")
        for collection in names:
            if await asyncio.to_thread(milvus.has_collection,collection):
                await asyncio.to_thread(milvus.drop_collection,collection)
            metadata["cleanup"][collection]=not await asyncio.to_thread(milvus.has_collection,collection)
        await asyncio.to_thread(milvus.close)
        redis=Redis(host=settings.REDIS_HOST,port=settings.REDIS_PORT,password=settings.REDIS_PASSWORD or None,db=settings.REDIS_DB)
        keys=[key async for key in redis.scan_iter() if run_id.encode() in key or any(str(uid).encode() in key for uid in account_ids)]
        keys.extend([registry_key(doc.name).encode(),(registry_key(doc.name)+":lock").encode()])
        if keys:
            await redis.delete(*keys)
        metadata["cleanup"]["redis"]=not [key async for key in redis.scan_iter() if run_id.encode() in key or any(str(uid).encode() in key for uid in account_ids)]
        await redis.aclose()
        # 此文件内容带唯一run_id，仅可能由本次UI上传创建。
        from src.infra.minio_client import get_minio_client
        minio=get_minio_client()
        digest=hashlib.sha256(doc.read_bytes()).hexdigest()
        for scope,department in [("public",0),("restricted",0),("doctor",7)]:
            await asyncio.to_thread(minio.remove_object,settings.MINIO_BUCKET,f"knowledge/{scope}/{department}/sop/{digest}.txt")
        await admin.execute(f'DROP DATABASE "{run_id}"')
        metadata["cleanup"]["postgres"]=not await admin.fetchval("SELECT 1 FROM pg_database WHERE datname=$1",run_id)
        await admin.close()
        metadata_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    parser.add_argument("--api-port",type=int,default=18080)
    parser.add_argument("--ui-port",type=int,default=17860)
    args=parser.parse_args()
    asyncio.run(run(args.directory,args.api_port,args.ui_port))


if __name__=="__main__":
    main()
