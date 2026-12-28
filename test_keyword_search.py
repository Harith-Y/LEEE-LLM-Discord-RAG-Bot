from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from openai import BadRequestError
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.utils import node_to_metadata_dict

from src.services.querying import QueryService, Config


class RetrievalTests(IsolatedAsyncioTestCase):
    async def test_outage_and_recovery(self):
        service = QueryService()
        service.embedding_service = MagicMock()
        db = service.embedding_service.pinecone_index
        db.list.return_value = [["a"], ["b"]]
        db.fetch.side_effect = [
            SimpleNamespace(vectors={"a": SimpleNamespace(metadata={"text": "LEEE exam tips"})}),
            SimpleNamespace(vectors={"b": SimpleNamespace(metadata=node_to_metadata_dict(
                TextNode(text="LEEE eligibility criteria", metadata={"file_name": "guide"})
            ))}),
        ]
        response = httpx.Response(
            400, request=httpx.Request("POST", "https://example.org"),
            json={"detail": "DEGRADED function cannot be invoked"},
        )
        error = BadRequestError("400", response=response, body=None)
        index = MagicMock()
        retrieve = AsyncMock(side_effect=[error, error, [TextNode(text="Recovered")]])
        index.as_retriever.return_value.aretrieve = retrieve
        llm = MagicMock(acomplete=AsyncMock(return_value=SimpleNamespace(text="answer")))
        service.embedding_service.get_llm_chain.return_value = [("test", "model", llm)]
        query = "What is the eligibility criteria for LEEE?"
        with patch("src.services.querying.Settings"), patch.object(Config, "PINECONE_NAMESPACE", "bot"):
            with self.assertLogs("src.services.querying", level="WARNING") as logs:
                self.assertEqual(await service._run_query(index, query), "answer")
                prompt = llm.acomplete.await_args.args[0]
                self.assertLess(prompt.index("LEEE eligibility criteria"), prompt.index("LEEE exam tips"))
                self.assertIn("degraded=True", logs.output[0])
                self.assertEqual(await service._run_query(index, "xyzabc"), service._get_no_results_response())
            await service._run_query(index, query)
            self.assertIn("Recovered", llm.acomplete.await_args.args[0])
        db.list.assert_called_once_with(namespace="bot", limit=100)
        self.assertEqual(db.fetch.call_count, 2)
        self.assertTrue(all(c.kwargs["namespace"] == "bot" for c in db.fetch.call_args_list))
        self.assertEqual(llm.acomplete.await_count, 2)
