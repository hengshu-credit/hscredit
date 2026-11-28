"""在隔离的测试索引中验证天枢日志查询和超过一万条的快照分页。"""

import os
import uuid

import pytest

from hscredit.database import Database


@pytest.mark.skipif(not os.getenv("HSCREDIT_TEST_ELASTICSEARCH_URL"), reason="未配置 HSCREDIT_TEST_ELASTICSEARCH_URL")
def test_tianshu_indices_and_deep_pagination():
    from elasticsearch.helpers import bulk

    prefix = "hscredit-it-" + uuid.uuid4().hex
    executions = f"{prefix}-execution-log-v1-"
    calls = f"{prefix}-runtime-call-v1-2026.11"
    indices = [executions + month for month in ("2026.10", "2026.11")] + [calls]
    fields = {
        "trace_id": {"type": "keyword"}, "root_trace_id": {"type": "keyword"},
        "module_type": {"type": "keyword"}, "id": {"type": "long"},
    }
    with Database("es", hosts=os.environ["HSCREDIT_TEST_ELASTICSEARCH_URL"], api_key=os.getenv("HSCREDIT_TEST_ELASTICSEARCH_API_KEY")) as db:
        client = db.native_client
        created = []
        try:
            for index in indices:
                client.indices.create(index=index, mappings={"properties": fields})
                created.append(index)
            bulk(client, (
                {"_index": indices[n % 2], "_source": {"id": n, "trace_id": f"order-{n}", "body": "sealed"}}
                for n in range(10003)
            ))
            for n, module in enumerate(("DATASOURCE", "DATABASE")):
                client.index(index=calls, document={"id": n, "module_type": module, "root_trace_id": "order-17"})
            client.indices.refresh(index=indices)

            log = db.read_one(executions + "*", {"term": {"trace_id": "order-17"}}, projection=["id", "trace_id"])
            assert log == {"id": 17, "trace_id": "order-17"}
            selector = {"bool": {"filter": [{"term": {"root_trace_id": log["trace_id"]}}, {"term": {"module_type": "DATASOURCE"}}]}}
            assert db.read_many(calls, selector, projection=["id"], page_size=1) == [{"id": 0}]
            rows = db.read_many(executions + "*", sort=["id"], projection=["id"], page_size=750)
            assert [row["id"] for row in rows] == list(range(10003))
        finally:
            if created:
                client.indices.delete(index=created)
