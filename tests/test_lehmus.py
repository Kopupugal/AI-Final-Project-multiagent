import json
import unittest
from io import BytesIO
from unittest.mock import patch

from venturewise.lehmus import LehmusClient, LehmusError


class FakeResponse(BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class LehmusClientTests(unittest.TestCase):
    def make_client(self) -> LehmusClient:
        return LehmusClient(api_key="test-key", model="test-model", endpoint="https://unit.test")

    def test_defaults_to_recommended_lehmus_model(self) -> None:
        with patch("venturewise.lehmus.load_local_env"), patch.dict(
            "os.environ", {"LEHMUS_API_KEY": "test-key"}, clear=True
        ):
            client = LehmusClient()

        self.assertEqual(client.model, "jwwqblcgkizlhxjjbkcp")

    @patch("venturewise.lehmus.urlopen")
    def test_extracts_responses_api_text_and_sends_expected_payload(self, mocked_urlopen) -> None:
        mocked_urlopen.return_value = FakeResponse(json.dumps({
            "output": [{"content": [{"type": "output_text", "text": "{\"ok\": true}"}]}]
        }).encode())

        result = self.make_client().generate_json("Return a JSON object")

        self.assertEqual(result, {"ok": True})
        request = mocked_urlopen.call_args.args[0]
        self.assertEqual(request.headers["Authorization"], "Bearer test-key")
        self.assertEqual(json.loads(request.data)["model"], "test-model")

    @patch("venturewise.lehmus.urlopen")
    def test_rejects_non_json_model_output(self, mocked_urlopen) -> None:
        mocked_urlopen.return_value = FakeResponse(json.dumps({"output_text": "not json"}).encode())
        with self.assertRaises(LehmusError):
            self.make_client().generate_json("Return JSON")

    def test_missing_api_key_fails_before_network_call(self) -> None:
        with patch.dict("os.environ", {"LEHMUS_API_KEY": ""}):
            with self.assertRaises(LehmusError):
                LehmusClient(api_key="")


if __name__ == "__main__":
    unittest.main()