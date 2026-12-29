import json
import unittest
from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import requests
from sun_assistant import (
    TOOLS,
    ToolArgumentError,
    execute_tool,
    log_provider_failure,
    process_user_message,
    request_needs_solar_data,
    safe_provider_error_message,
    validate_tool_arguments,
)


class ToolArgumentTests(unittest.TestCase):
    def test_solar_request_guard_distinguishes_factual_and_general_questions(self):
        self.assertTrue(
            request_needs_solar_data(
                [{"role": "user", "content": "When is golden hour?"}],
                {"location": "Oslo", "date": "2026-06-21"},
            )
        )
        self.assertFalse(
            request_needs_solar_data(
                [{"role": "user", "content": "What causes blue hour?"}]
            )
        )

    def test_valid_tool_arguments_are_normalized(self):
        self.assertEqual(
            validate_tool_arguments(
                "get_sun_information",
                {"location": "  Paris, France ", "date": "2026-06-21"},
            ),
            {"location": "Paris, France", "date": "2026-06-21"},
        )

    def test_rejects_invalid_date_extra_keys_and_boolean_month(self):
        with self.assertRaises(ToolArgumentError):
            validate_tool_arguments(
                "get_golden_hour", {"location": "Paris", "date": "2026-02-30"}
            )
        with self.assertRaises(ToolArgumentError):
            validate_tool_arguments(
                "get_sun_information",
                {"location": "Paris", "date": "2026-06-21", "extra": 1},
            )
        with self.assertRaises(ToolArgumentError):
            validate_tool_arguments(
                "get_monthly_daylight", {"location": "Paris", "year": 2026, "month": True}
            )

    def test_schemas_are_strict_and_match_required_fields(self):
        self.assertEqual(len(TOOLS), 4)
        for tool in TOOLS:
            function = tool["function"]
            self.assertFalse(function["parameters"]["additionalProperties"])
            self.assertEqual(
                set(function["parameters"]["required"]),
                set(function["parameters"]["properties"]),
            )


class GroqDiagnosticsTests(unittest.TestCase):
    class Failure(Exception):
        def __init__(self, message, status, code=None):
            super().__init__(message)
            self.status_code = status
            self.code = code
            self.param = "model" if status == 400 else None
            self.request_id = "req_test_123"

    def test_status_errors_have_distinct_safe_messages(self):
        cases = [
            (401, None, "rejected the API key"),
            (403, None, "does not have permission"),
            (400, None, "rejected this request"),
            (404, None, "model was not found"),
            (429, "credit_balance_exhausted", "no available credits"),
            (429, "rate_limit_exceeded", "rate limit was reached"),
            (503, None, "temporarily unavailable"),
        ]
        for status, code, expected in cases:
            with self.subTest(status=status, code=code):
                message = safe_provider_error_message(self.Failure("private API details", status, code))
                self.assertIn(expected, message)
                self.assertNotIn("private API details", message)

    def test_network_and_timeout_errors_have_distinct_messages(self):
        class APIConnectionError(Exception):
            pass

        class APITimeoutError(Exception):
            pass

        self.assertIn(
            "could not connect",
            safe_provider_error_message(APIConnectionError("offline")),
        )
        self.assertIn(
            "timed out",
            safe_provider_error_message(APITimeoutError("timeout")),
        )

    def test_server_log_records_diagnostics_and_traceback_but_redacts_key(self):
        key = "demo-secret-value-that-must-stay-private"
        try:
            raise self.Failure(f"request failed using {key}", 429, "credit_balance_exhausted")
        except self.Failure as error:
            with self.assertLogs("suncast.groq", level="ERROR") as captured:
                message = log_provider_failure(error, api_key=key)
        logs = "\n".join(captured.output)
        self.assertIn("status_code=429", logs)
        self.assertIn("credit_balance_exhausted", logs)
        self.assertIn("req_test_123", logs)
        self.assertIn("Traceback", logs)
        self.assertNotIn(key, logs)
        self.assertIn("no available credits", message)


class ToolExecutionTests(unittest.TestCase):
    @patch("sun_assistant.get_sun_data")
    @patch("sun_assistant.geocode_location")
    def test_get_sun_information_returns_actual_structured_fields(self, geocode, sun_data):
        geocode.return_value = {
            "latitude": 48.86,
            "longitude": 2.35,
            "display_name": "Paris, France",
        }
        sun_data.return_value = {
            "date": "2026-06-21",
            "tzid": "Europe/Paris",
            "sunrise": "2026-06-21T05:47:00+02:00",
            "sunset": "2026-06-21T21:58:00+02:00",
            "solar_noon": "2026-06-21T13:52:00+02:00",
            "day_length": 58260,
            "golden_hour": {"morning": {"begin": "a", "end": "b"}},
            "blue_hour": {"evening": {"begin": "c", "end": "d"}},
        }
        result = execute_tool(
            "get_sun_information", {"location": "Paris", "date": "2026-06-21"}
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["timezone"], "Europe/Paris")
        self.assertEqual(result["daylight_duration"], "16h 11m")
        self.assertEqual(result["golden_hour"]["morning"]["begin"], "a")
        sun_data.assert_called_once_with(48.86, 2.35, date(2026, 6, 21))

    @patch("sun_assistant.get_sun_data")
    @patch("sun_assistant.geocode_location")
    def test_golden_hour_tool_returns_intervals_only(self, geocode, sun_data):
        geocode.return_value = {"latitude": 1, "longitude": 2, "display_name": "X"}
        sun_data.return_value = {
            "date": "2026-06-21",
            "tzid": "UTC",
            "golden_hour": {
                "morning": {"begin": "06:00", "end": "07:00"},
                "evening": {"begin": "19:00", "end": "20:00"},
            },
            "blue_hour": {"morning": {"begin": "05:00", "end": "06:00"}},
        }
        result = execute_tool(
            "get_golden_hour", {"location": "X", "date": "2026-06-21"}
        )
        self.assertEqual(result["golden_hour"]["evening"]["begin"], "19:00")
        self.assertNotIn("blue_hour", result)

    @patch("sun_assistant.geocode_location", side_effect=requests.Timeout())
    def test_api_failure_returns_safe_message(self, geocode):
        result = execute_tool(
            "get_sun_information", {"location": "X", "date": "2026-06-21"}
        )
        self.assertFalse(result["ok"])
        self.assertIn("timed out", result["error"])
        self.assertNotIn("Timeout", result["error"])

    @patch("sun_assistant.get_sun_data")
    @patch("sun_assistant.geocode_location")
    def test_compare_daylight_calculates_signed_difference(self, geocode, sun_data):
        geocode.return_value = {"latitude": 1, "longitude": 2, "display_name": "X"}
        sun_data.side_effect = [
            {"date": "2026-06-01", "tzid": "UTC", "day_length": 40000},
            {"date": "2026-06-21", "tzid": "UTC", "day_length": 50000},
        ]
        result = execute_tool(
            "compare_daylight",
            {"location": "X", "date1": "2026-06-01", "date2": "2026-06-21"},
        )
        self.assertEqual(result["difference_date2_minus_date1_seconds"], 10000)
        self.assertTrue(result["date2_has_more_daylight"])
        self.assertEqual(sun_data.call_count, 2)

    @patch("sun_assistant.get_sun_range_data")
    @patch("sun_assistant.geocode_location")
    def test_monthly_tool_uses_single_range_call_and_skips_null_values(self, geocode, range_data):
        geocode.return_value = {"latitude": 1, "longitude": 2, "display_name": "X"}
        range_data.return_value = {
            "tzid": "UTC",
            "days": [
                {"date": "2026-02-01", "day_length": 36000},
                {"date": "2026-02-02", "day_length": None},
                {"date": "2026-02-03", "day_length": 39600},
            ],
        }
        result = execute_tool(
            "get_monthly_daylight", {"location": "X", "year": 2026, "month": 2}
        )
        self.assertEqual(result["available_day_count"], 3)
        self.assertEqual(result["summary"]["shortest_daylight_seconds"], 36000)
        self.assertEqual(len(result["daily_values"]), 3)
        range_data.assert_called_once()


class ChatCompletionsLoopTests(unittest.TestCase):
    def test_general_question_returns_model_text_without_tool_call(self):
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(
                create=unittest.mock.Mock(
                    return_value=SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(
                            role="assistant", content="Twilight is sunlight scattered by the atmosphere.", tool_calls=None
                        ))]
                    )
                )
            ))
        )
        answer = process_user_message(
            client, [{"role": "user", "content": "What causes twilight?"}]
        )
        self.assertIn("atmosphere", answer)
        client.chat.completions.create.assert_called_once()
        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["tool_choice"], "auto")
        self.assertEqual(len(kwargs["tools"]), 4)

    def test_tool_result_returns_with_matching_tool_call_id(self):
        tool_response = SimpleNamespace(choices=[SimpleNamespace(message={
            "role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function", "function": {
                    "name": "get_golden_hour",
                    "arguments": json.dumps({"location": "Paris", "date": "2026-06-21"}),
                },
            }],
        })])
        final_response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            role="assistant", content="Morning: 6–7 AM (retrieved).", tool_calls=None
        ))])
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(
                create=unittest.mock.Mock(side_effect=[tool_response, final_response])
            ))
        )
        activity = []
        with patch("sun_assistant.execute_tool", return_value={"ok": True, "timezone": "Europe/Paris"}) as execute:
            answer = process_user_message(
                client,
                [{"role": "user", "content": "When is golden hour?"}],
                dashboard_context={"location": "Paris, France", "date": "2026-06-21", "timezone": "Europe/Paris"},
                on_tool_activity=activity.append,
            )
        self.assertEqual(answer, "Morning: 6–7 AM (retrieved).")
        self.assertEqual(activity, ["get_golden_hour"])
        execute.assert_called_once()
        second_messages = client.chat.completions.create.call_args_list[1].kwargs["messages"]
        self.assertEqual(second_messages[-1]["role"], "tool")
        self.assertEqual(second_messages[-1]["tool_call_id"], "call_1")
        self.assertEqual(second_messages[-2]["tool_calls"][0]["id"], "call_1")

    def test_unknown_tool_and_malformed_json_return_tool_messages(self):
        tool_response = SimpleNamespace(choices=[SimpleNamespace(message={
            "role": "assistant", "content": None, "tool_calls": [
                {"id": "unknown_call", "type": "function", "function": {
                    "name": "not_a_suncast_tool", "arguments": "{}"
                }},
                {"id": "bad_json_call", "type": "function", "function": {
                    "name": "get_golden_hour", "arguments": "{"
                }},
            ],
        })])
        final_response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            role="assistant", content="Please clarify your question.", tool_calls=None
        ))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=unittest.mock.Mock(side_effect=[tool_response, final_response])
        )))
        with patch("sun_assistant.execute_tool") as execute:
            process_user_message(client, [{"role": "user", "content": "Hello"}])
        execute.assert_not_called()
        returned_messages = client.chat.completions.create.call_args_list[1].kwargs["messages"]
        tool_messages = [message for message in returned_messages if message["role"] == "tool"]
        self.assertEqual([message["tool_call_id"] for message in tool_messages], ["unknown_call", "bad_json_call"])
        self.assertIn("not available", tool_messages[0]["content"])
        self.assertIn("valid JSON", tool_messages[1]["content"])

    def test_multiple_tool_calls_are_executed_and_iteration_is_bounded(self):
        call_response = SimpleNamespace(choices=[SimpleNamespace(message={
            "role": "assistant", "content": None, "tool_calls": [
                {"id": "1", "type": "function", "function": {
                    "name": "get_golden_hour",
                    "arguments": json.dumps({"location": "X", "date": "2026-06-21"}),
                }},
                {"id": "2", "type": "function", "function": {
                    "name": "get_sun_information",
                    "arguments": json.dumps({"location": "X", "date": "2026-06-21"}),
                }},
            ],
        })])
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=unittest.mock.Mock(return_value=call_response)))
        )
        with patch("sun_assistant.execute_tool", return_value={"ok": True}) as execute:
            answer = process_user_message(
                client,
                [{"role": "user", "content": "Compare solar info"}],
                max_tool_rounds=1,
            )
        self.assertIn("lookup limit", answer)
        self.assertEqual(execute.call_count, 2)
        self.assertEqual(client.chat.completions.create.call_count, 2)

    def test_data_request_without_tool_call_does_not_return_model_timings(self):
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(
                create=unittest.mock.Mock(
                    return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                        role="assistant", content="Sunrise is at 6:17 AM.", tool_calls=None
                    ))])
                )
            ))
        )
        answer = process_user_message(
            client,
            [{"role": "user", "content": "When is sunrise tomorrow?"}],
            dashboard_context={"location": "Oslo", "date": "2026-06-21", "timezone": "Europe/Oslo"},
        )
        self.assertNotIn("6:17", answer)
        self.assertIn("verified SunCast lookup", answer)

    def test_tool_failure_blocks_unverified_final_solar_values(self):
        tool_response = SimpleNamespace(choices=[SimpleNamespace(message={
            "role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function", "function": {
                    "name": "get_golden_hour",
                    "arguments": json.dumps({"location": "X", "date": "2026-06-21"}),
                },
            }],
        })])
        final_response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            role="assistant", content="Golden hour begins at 6:10 AM.", tool_calls=None
        ))])
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(
                create=unittest.mock.Mock(side_effect=[tool_response, final_response])
            ))
        )
        with patch(
            "sun_assistant.execute_tool",
            return_value={"ok": False, "error": "unavailable"},
        ):
            answer = process_user_message(
                client,
                [{"role": "user", "content": "When is golden hour?"}],
                dashboard_context={"location": "X", "date": "2026-06-21", "timezone": "UTC"},
            )
        self.assertNotIn("6:10", answer)
        self.assertIn("couldn't retrieve verified solar data", answer)


if __name__ == "__main__":
    unittest.main()
